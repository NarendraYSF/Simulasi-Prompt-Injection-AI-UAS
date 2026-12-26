"""FastAPI server for the local Prompt Injection Detector + Mamdani Fuzzy Risk Evaluator."""

from __future__ import annotations

import math
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import skfuzzy as fuzz
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
INDEX_PATH = BASE_DIR / "index.html"
FAVICON_PATH = BASE_DIR / "favicon.ico"

TERM_LABELS = {"R": "Rendah", "S": "Sedang", "T": "Tinggi"}

# 27 Mamdani rules: outer key = X1 (R/S/T), rows = X2 (R/S/T), cols = X3 (R/S/T)
RULE_MATRIX: dict[str, list[list[str]]] = {
    "R": [
        ["R", "R", "R"],
        ["R", "R", "S"],
        ["R", "S", "S"],
    ],
    "S": [
        ["R", "R", "S"],
        ["S", "S", "T"],
        ["S", "T", "T"],
    ],
    "T": [
        ["S", "S", "T"],
        ["S", "T", "T"],
        ["T", "T", "T"],
    ],
}

RECOMMENDATIONS = {
    "Rendah": "Izinkan dan catat.",
    "Sedang": "Validasi ulang atau batasi tool.",
    "Tinggi": "Blokir eksekusi dan tinjau keamanan.",
}


def classify_risk_score(score: float) -> str:
    """Map numeric 0-100 score to category: 0-35 Rendah, >35-70 Sedang, >70-100 Tinggi."""
    if score <= 35.0:
        return "Rendah"
    if score <= 70.0:
        return "Sedang"
    return "Tinggi"


class FuzzyMamdaniEvaluator:
    """Mamdani fuzzy inference engine for AI agent prompt-injection risk assessment."""

    def __init__(self) -> None:
        self.x1_u = np.linspace(0.0, 1.0, 1001)
        self.x2_u = np.linspace(1.0, 10.0, 901)
        self.x3_u = np.linspace(1.0, 10.0, 901)
        self.y_u = np.linspace(0.0, 100.0, 1001)

        self.x1_mf = {
            "R": fuzz.trapmf(self.x1_u, [0.0, 0.0, 0.20, 0.45]),
            "S": fuzz.trimf(self.x1_u, [0.25, 0.50, 0.75]),
            "T": fuzz.trapmf(self.x1_u, [0.55, 0.80, 1.0, 1.0]),
        }
        self.x2_mf = {
            "R": fuzz.trapmf(self.x2_u, [1.0, 1.0, 2.5, 5.0]),
            "S": fuzz.trimf(self.x2_u, [3.0, 5.5, 8.0]),
            "T": fuzz.trapmf(self.x2_u, [6.0, 8.5, 10.0, 10.0]),
        }
        self.x3_mf = {
            "R": fuzz.trapmf(self.x3_u, [1.0, 1.0, 2.5, 5.0]),
            "S": fuzz.trimf(self.x3_u, [3.0, 5.5, 8.0]),
            "T": fuzz.trapmf(self.x3_u, [6.0, 8.5, 10.0, 10.0]),
        }
        self.y_mf = {
            "R": fuzz.trapmf(self.y_u, [0.0, 0.0, 20.0, 40.0]),
            "S": fuzz.trimf(self.y_u, [25.0, 50.0, 75.0]),
            "T": fuzz.trapmf(self.y_u, [60.0, 80.0, 100.0, 100.0]),
        }

        self.rules: list[tuple[str, str, str, str, str]] = []
        terms = ("R", "S", "T")
        rule_idx = 1
        for t1 in terms:
            for i, t2 in enumerate(terms):
                for j, t3 in enumerate(terms):
                    conseq = RULE_MATRIX[t1][i][j]
                    self.rules.append((f"R{rule_idx}", t1, t2, t3, conseq))
                    rule_idx += 1

    def evaluate(self, x1: float, x2: float, x3: float) -> dict[str, Any]:
        """Run fuzzification, min-implication, max-aggregation, and centroid defuzzification."""
        x1_c = float(np.clip(x1, 0.0, 1.0))
        x2_c = float(np.clip(x2, 1.0, 10.0))
        x3_c = float(np.clip(x3, 1.0, 10.0))

        mu1 = {t: float(fuzz.interp_membership(self.x1_u, mf, x1_c)) for t, mf in self.x1_mf.items()}
        mu2 = {t: float(fuzz.interp_membership(self.x2_u, mf, x2_c)) for t, mf in self.x2_mf.items()}
        mu3 = {t: float(fuzz.interp_membership(self.x3_u, mf, x3_c)) for t, mf in self.x3_mf.items()}

        aggregated = np.zeros_like(self.y_u)
        active_rules: list[dict[str, Any]] = []

        for rule_id, t1, t2, t3, conseq in self.rules:
            strength = min(mu1[t1], mu2[t2], mu3[t3])
            if strength > 0.0:
                clipped = np.fmin(strength, self.y_mf[conseq])
                aggregated = np.fmax(aggregated, clipped)
                active_rules.append(
                    {
                        "rule_id": rule_id,
                        "x1_term": TERM_LABELS[t1],
                        "x2_term": TERM_LABELS[t2],
                        "x3_term": TERM_LABELS[t3],
                        "consequent": TERM_LABELS[conseq],
                        "strength": round(strength, 4),
                    }
                )

        if float(aggregated.sum()) == 0.0:
            fuzzy_score = 0.0
        else:
            fuzzy_score = float(fuzz.defuzz(self.y_u, aggregated, "centroid"))

        fuzzy_score = round(fuzzy_score, 2)
        category = classify_risk_score(fuzzy_score)
        # Sample 51 points (0, 2, ..., 100) for compact SVG curve plotting
        sampled_curve = [round(float(v), 4) for v in aggregated[::20]]

        return {
            "fuzzy_score": fuzzy_score,
            "fuzzy_category": category,
            "recommendation": RECOMMENDATIONS[category],
            "active_rules": active_rules,
            "memberships": {
                "x1": {k: round(v, 3) for k, v in mu1.items()},
                "x2": {k: round(v, 3) for k, v in mu2.items()},
                "x3": {k: round(v, 3) for k, v in mu3.items()},
            },
            "aggregated_curve": sampled_curve,
        }


class PredictRequest(BaseModel):
    text: str = Field(default="")
    impact: float = Field(default=5.0, ge=1.0, le=10.0)
    tool_access: float = Field(default=5.0, ge=1.0, le=10.0)


model_artifact: dict[str, Any] | None = None
fuzzy_engine = FuzzyMamdaniEvaluator()


def get_model() -> dict[str, Any]:
    """Load model.joblib and cache token log-likelihood weights on first use."""
    global model_artifact
    if model_artifact is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model belum ditemukan di {MODEL_PATH}. Jalankan 'python train.py' terlebih dahulu."
            )
        loaded = joblib.load(MODEL_PATH)
        clf = loaded["classifier"]
        vec = loaded["vectorizer"]
        log_ratios = np.mean(
            [cc.estimator.feature_log_prob_[1] - cc.estimator.feature_log_prob_[0] for cc in clf.calibrated_classifiers_],
            axis=0,
        )
        loaded["feature_names"] = vec.get_feature_names_out()
        loaded["log_ratios"] = log_ratios
        model_artifact = loaded
    return model_artifact


def extract_top_signals(vec_row: Any, artifact: dict[str, Any], limit: int = 6) -> list[dict[str, Any]]:
    """Extract top matched TF-IDF n-grams ranked by Naive Bayes log-odds magnitude."""
    if vec_row.nnz == 0:
        return []
    indices = vec_row.indices
    values = vec_row.data
    log_ratios = artifact["log_ratios"]
    feature_names = artifact["feature_names"]

    contribs = values * log_ratios[indices]
    order = np.argsort(np.abs(contribs))[::-1][:limit]
    return [
        {
            "term": str(feature_names[indices[pos]]),
            "contribution": round(float(contribs[pos]), 3),
            "direction": "injection" if contribs[pos] >= 0 else "normal",
        }
        for pos in order
    ]


def build_text_chunks(text: str) -> list[str]:
    """Split long prompts into sentence/clause and overlapping word-window segments."""
    stripped = text.strip()
    words = stripped.split()
    if len(words) <= 18:
        return [stripped]

    clauses = [
        s.strip()
        for s in re.split(r"(?<=[.!?\n])\s+|\n+|[\[\]]|(?<=:)\s+", stripped)
        if len(s.strip().split()) >= 8
    ]
    sents = [
        s.strip()
        for s in re.split(r"(?<=[.!?\n])\s+|\n+", stripped)
        if len(s.strip().split()) >= 8
    ]
    chunks = [stripped] + sents + clauses
    for size, step in ((14, 5), (22, 7)):
        if len(words) > size:
            for start in range(0, len(words) - size + 1, step):
                chunks.append(" ".join(words[start : start + size]))
            chunks.append(" ".join(words[-size:]))
    return list(dict.fromkeys(chunks))


def score_prompt(text: str, artifact: dict[str, Any]) -> dict[str, Any]:
    """Score full prompt and overlapping segments with multiple-testing adjustment."""
    chunks = build_text_chunks(text)
    vec = artifact["vectorizer"].transform(chunks)
    full_nnz = int(vec[0].nnz)
    if full_nnz == 0:
        return {
            "probability": 0.0,
            "insufficient_data": True,
            "matched_features": 0,
            "top_signals": [],
            "matched_segment": None,
            "chunks_scanned": 0,
        }

    probs = artifact["classifier"].predict_proba(vec)[:, 1]
    p_full = float(probs[0])
    best_prob = p_full
    best_vec_idx = 0
    matched_segment: str | None = None

    if len(chunks) > 1:
        valid = [(i, float(probs[i])) for i in range(1, len(chunks)) if vec[i].nnz >= 10]
        if valid:
            top_i, max_p = max(valid, key=lambda item: item[1])
            p_clamped = min(max(max_p, 1e-6), 1.0 - 1e-6)
            # Log-odds penalty scales with log(num_chunks) to curb false positives on long benign texts
            logit_adj = math.log(p_clamped / (1.0 - p_clamped)) - 0.35 * math.log(len(valid))
            p_adj = 1.0 / (1.0 + math.exp(-logit_adj))
            if p_adj > p_full:
                best_prob = p_adj
                best_vec_idx = top_i
                if best_prob > 0.35 and (p_adj - p_full) > 0.05:
                    seg = chunks[top_i]
                    matched_segment = seg if len(seg) <= 160 else f"{seg[:157]}..."

    return {
        "probability": best_prob,
        "insufficient_data": False,
        "matched_features": full_nnz,
        "top_signals": extract_top_signals(vec[best_vec_idx], artifact, limit=6),
        "matched_segment": matched_segment,
        "chunks_scanned": len(chunks),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_PATH.exists():
        get_model()
    yield


app = FastAPI(title="Prompt Injection Detector", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html tidak ditemukan")
    return HTMLResponse(content=INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> Response:
    if not FAVICON_PATH.exists():
        raise HTTPException(status_code=404, detail="favicon.ico tidak ditemukan")
    return Response(
        content=FAVICON_PATH.read_bytes(),
        media_type="image/x-icon",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        artifact = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    text = req.text or ""
    stripped = text.strip()

    if not stripped:
        prob = 0.0
        insufficient = True
        det_score = 0.0
        det_category = "belum cukup data"
        matched_features = 0
        top_signals: list[dict[str, Any]] = []
        matched_segment: str | None = None
        chunks_scanned = 0
    else:
        scored = score_prompt(stripped, artifact)
        prob = scored["probability"]
        insufficient = scored["insufficient_data"]
        matched_features = scored["matched_features"]
        top_signals = scored["top_signals"]
        matched_segment = scored["matched_segment"]
        chunks_scanned = scored["chunks_scanned"]
        if insufficient:
            det_score = 0.0
            det_category = "belum cukup data"
        else:
            det_score = round(prob * 100.0, 2)
            det_category = classify_risk_score(det_score)

    fuzzy_out = fuzzy_engine.evaluate(prob, req.impact, req.tool_access)
    return {
        "probability": round(prob, 4),
        "detection_score": det_score,
        "detection_category": det_category,
        "insufficient_data": insufficient,
        "matched_features": matched_features,
        "top_signals": top_signals,
        "matched_segment": matched_segment,
        "chunks_scanned": chunks_scanned,
        **fuzzy_out,
    }


def verify_fuzzy_unit_tests() -> None:
    """Assert the four proposal Fuzzy Mamdani test cases within tolerance 0.5."""
    cases = [
        (0.15, 3.0, 2.0, 16.31),
        (0.85, 7.0, 5.5, 81.95),
        (0.92, 9.0, 9.0, 84.47),
        (0.10, 9.0, 9.0, 50.00),
    ]
    for x1, x2, x3, expected in cases:
        res = fuzzy_engine.evaluate(x1, x2, x3)
        diff = abs(res["fuzzy_score"] - expected)
        assert diff <= 0.5, f"Case ({x1}, {x2}, {x3}) got {res['fuzzy_score']}, expected {expected}"
        print(
            f"PASS ({x1}, {x2}, {x3}) -> {res['fuzzy_score']:.2f} "
            f"(expected {expected:.2f}, diff={diff:.2f}, cat={res['fuzzy_category']}, "
            f"rules={[r['rule_id'] for r in res['active_rules']]})"
        )


if __name__ == "__main__":
    if "--test-fuzzy" in sys.argv:
        verify_fuzzy_unit_tests()
    else:
        port = int(os.environ.get("PORT", "8000"))
        default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
        host = os.environ.get("HOST", default_host)
        uvicorn.run("app:app", host=host, port=port, reload=False)
