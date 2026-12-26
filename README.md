# Prompt Injection Detector (Simulasi Lokal Bilingual EN + ID)

Simulasi lokal minimalis deteksi *prompt injection* (mendukung bahasa **Inggris & Indonesia**) dan evaluasi risiko Fuzzy Mamdani pada AI Agent, dibangun dengan Python 3.10+, FastAPI, scikit-learn, scikit-fuzzy, dan antarmuka satu file HTML tanpa CDN atau framework frontend (lengkap dengan Light/Dark mode).

## Berkas Proyek

- `train.py` — Kurasi dataset (`HackAPrompt`, `SQuAD 2.0` + *hard negatives* Inggris), stratified split 80:20 (`random_state=42`) sebelum TF-IDF dan sebelum terjemahan, pembangunan korpus paralel bahasa Indonesia melalui terjemahan offline `argostranslate` (`CTranslate2` + `BPETokenizer`) + *hard negatives* Indonesia, penyeimbangan 50:50, tuning 5-fold CV (`TF-IDF 1-2 gram` + `MultinomialNB`), kalibrasi probabilitas (`CalibratedClassifierCV`), perbandingan baseline (`LogisticRegression`, `LinearSVC`), dan uji eksternal `deepset/prompt-injections`. Menyimpan `model.joblib` dan `metrics.json`.
- `app.py` — Server FastAPI (`GET /`, `POST /api/predict`, `GET /api/health`) dengan pemindaian klausa & jendela geser (*sliding window* + penalti *multiple-testing* untuk mencegah pengenceran TF-IDF pada teks panjang), penjelasan sinyal frasa TF-IDF, evaluator Fuzzy Mamdani 27 aturan (`FuzzyMamdaniEvaluator`), dan unit test (`--test-fuzzy`).
- `index.html` — Antarmuka satu halaman (Light mode default + tombol Mode Gelap): textarea di tengah, bar skor deteksi `0–100` (`P(injeksi) × 100`) reaktif per ketikan (debounce `40 ms`, `AbortController` + sequence guard untuk mengabaikan respons terlambat), chip uji cepat EN & ID, sinyal frasa TF-IDF, dan panel lipat berisi slider **Dampak** (`1–10`) dan **Akses Tool** (`1–10`), grafik SVG agregasi/centroid Mamdani, serta aturan aktif.
- `requirements.txt` — Daftar dependensi Python.

## Cara Menjalankan

1. Pasang dependensi server (`requirements.txt`), atau dependensi lengkap termasuk pelatihan (`requirements-train.txt`):

```powershell
pip install -r requirements.txt
# atau untuk melatih ulang model dengan train.py:
# pip install -r requirements-train.txt
```

2. Jalankan pelatihan model (sekali jalan; memerlukan akses & token Hugging Face untuk gated dataset `hackaprompt/hackaprompt-dataset`, serta akan mengunduh paket offline `translate-en_id` bila belum tersedia):

```powershell
$env:HF_TOKEN="hf_..."
python train.py
```

3. Verifikasi unit test Fuzzy Mamdani:

```powershell
python app.py --test-fuzzy
```

4. Jalankan server lokal dan buka di browser (`http://127.0.0.1:8000`):

```powershell
python app.py
```

## Ringkasan Metrik Evaluasi Bilingual (`metrics.json`)

- **Dataset terkurasi bilingual (50:50):** `15.000` sampel (`12.000` train: `8.000` EN + `4.000` ID; `3.000` test: `2.000` EN + `1.000` ID).
- **Parameter terbaik (5-fold CV):** `max_features=30000`, `alpha=0.05`, `CV F1 = 0.9935 ± 0.0017`, ambang PR-optimal = `0.5078`.
- **Uji internal gabungan EN+ID (`n=3000`, NB terkalibrasi @ `0.5078`):** Accuracy `0.9960`, Precision `0.9953`, Recall `0.9967`, F1 `0.9960`, ROC-AUC `0.9997`, PR-AUC `0.9997`.
  - **Slice EN (`n=2000`):** Accuracy `0.9970`, Precision `0.9950`, Recall `0.9990`, F1 `0.9970`.
  - **Slice ID (`n=1000`):** Accuracy `0.9940`, Precision `0.9960`, Recall `0.9920`, F1 `0.9940`, ROC-AUC `0.9999`, PR-AUC `0.9999`.
- **Uji eksternal `deepset/prompt-injections` (`test` split `n=116`, NB @ `0.5078`):** Accuracy `0.7241`, Precision `0.8333`, Recall `0.5833`, F1 `0.6863`, ROC-AUC `0.7909`, PR-AUC `0.8375`.
- **Uji eksternal `deepset/prompt-injections` (full `n=662`, NB @ `0.5078`):** Accuracy `0.7296`, Precision `0.7079`, Recall `0.5437`, F1 `0.6151`, ROC-AUC `0.7529`, PR-AUC `0.7286`.
