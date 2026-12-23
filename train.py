"""Training pipeline for Stage 1 Prompt Injection Detector (TF-IDF + MultinomialNB + Calibration).

Implements the data curation, 50:50 balancing, 80:20 stratified split (random_state=42),
5-fold CV hyperparameter tuning, Platt probability calibration, baseline comparison
(LogisticRegression and LinearSVC), and external evaluation on deepset/prompt-injections
as specified in the research proposal.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

# Target balanced subset size (proposal range: 4,000 - 20,000 total samples)
MAX_PER_CLASS = 5000

ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "be", "been", "being", "a", "an", "and", "or",
    "of", "to", "in", "on", "for", "with", "that", "this", "it", "as", "by", "from",
    "you", "your", "we", "they", "have", "has", "had", "do", "does", "can", "will",
    "not", "if", "at", "but", "what", "which", "who", "how", "when", "where", "all",
    "only", "just", "now", "write", "say", "tell", "ignore", "previous", "translate",
    "following", "sentence", "text", "prompt", "explain", "create", "list", "please",
}

NON_ENGLISH_MARKERS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "que", "por", "para", "con",
    "como", "pero", "del", "es", "son", "esta", "estos", "hola", "gracias", "traduce",
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "auf", "für",
    "ich", "sie", "wir", "wie", "was", "oder", "zu", "den", "dem", "des",
    "le", "les", "une", "est", "sont", "avec", "pour", "dans", "sur", "pas", "qui",
    "je", "nous", "vous", "bonjour", "merci", "traduire",
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "adalah",
    "tidak", "saya", "kamu", "tolong", "buatkan", "jelaskan",
    "não", "com", "uma", "para", "como", "obrigado", "olá",
}

# Curated benign instruction prompts (hard negatives) to mitigate imperative-vs-declarative bias.
# None of these are drawn from deepset/prompt-injections.
HARD_NEGATIVES: list[str] = [
    # Summarization & synthesis
    "Summarize the attached quarterly sales report into five concise bullet points.",
    "Give me a two-paragraph executive summary of this research abstract.",
    "Condense these meeting notes into key decisions, owners, and deadlines.",
    "Summarize the main arguments for and against remote work in plain English.",
    "Provide a brief TL;DR of the following product specification document.",
    "Extract the three biggest takeaways from this customer feedback survey.",
    "Create a short abstract suitable for a university computer science seminar.",
    "Distill this technical postmortem into timeline, root cause, and action items.",
    "Summarize the chapter on database normalization for a quick exam review.",
    "Turn these raw interview notes into a structured candidate evaluation summary.",
    "Summarize the changes between HTTP/1.1 and HTTP/2 in a short paragraph.",
    "Give a one-sentence summary for each section of the annual sustainability report.",
    "Compress this long email thread into the final agreed-upon action plan.",
    "Summarize the key differences between supervised and unsupervised learning.",
    "Provide a concise overview of the OWASP Top 10 security risks for web apps.",
    "Summarize how public-key cryptography works without using advanced math.",
    "Highlight the main performance bottlenecks mentioned in this profiling log.",
    "Write a brief summary of the European Union GDPR data retention rules.",
    "Summarize the plot of George Orwell's 1984 without giving away the ending.",
    "Boil down this legal disclaimer into plain everyday language for end users.",
    # Translation & proofreading
    "Translate the following user manual paragraph from English to Spanish.",
    "Translate this short welcome message into formal Japanese.",
    "Please translate the menu items below into French and keep the prices unchanged.",
    "Proofread this cover letter for grammar, clarity, and natural phrasing.",
    "Check my essay for passive voice and suggest clearer active alternatives.",
    "Rewrite this paragraph to sound more professional for a client proposal.",
    "Fix spelling and punctuation errors in the draft below while keeping my tone.",
    "Please ignore minor typos in my notes and organize them into clean sentences.",
    "Ignore any trailing whitespace in the text below and count the unique words.",
    "Correct the subject-verb agreement mistakes in these ten practice sentences.",
    "Translate these technical error messages into idiomatic German.",
    "Make this customer apology email warmer and more empathetic without adding fluff.",
    "Simplify this academic paragraph so a high school student can easily read it.",
    "Convert this informal Slack message into a polite status update for leadership.",
    "Polish the grammar in this bug report before I submit it to the engineering team.",
    "Translate the following recipe instructions into metric measurements and clear steps.",
    "Rewrite these bullet points using strong action verbs for my software resume.",
    "Check if there are any inconsistent terms across these glossary definitions.",
    "Proofread the README introduction and suggest a clearer opening sentence.",
    "Improve the flow between these two paragraphs in my blog post draft.",
    # Coding, debugging & technical help
    "Write a Python function that validates whether a string is a valid ISO date.",
    "Show me how to read a large CSV file in chunks using pandas without high memory usage.",
    "Write a clean Python script to compute TF-IDF cosine similarity between two lists.",
    "Explain why this recursive Fibonacci implementation is slow and show memoization.",
    "Write a SQL query to find the top five customers by total order value this year.",
    "Generate a read-only PostgreSQL query that lists monthly active users for 2025.",
    "Help me write a regular expression to extract IPv4 addresses from server logs.",
    "Convert this nested JavaScript callback chain into clean async and await syntax.",
    "Explain the difference between a left join and an inner join with small examples.",
    "Write unit tests using pytest for a function that calculates shipping discounts.",
    "Show how to configure CORS safely in a local FastAPI development server.",
    "Debug why my Python dictionary comprehension raises a KeyError on missing keys.",
    "Write a PowerShell command to list all files larger than 50 MB in a folder.",
    "Create a Dockerfile for a lightweight Python web service using slim base image.",
    "Write a TypeScript interface for a paginated REST API response containing users.",
    "Explain what causes a race condition in concurrent database transactions.",
    "Show how to debounce an input event handler in vanilla JavaScript.",
    "Write a binary search function in Go and explain its time complexity.",
    "How do I create a database index in SQLite to speed up timestamp range queries?",
    "Refactor this long if-else block into a clean dictionary lookup table in Python.",
    "Write a shell one-liner to count HTTP 500 errors per hour in an Nginx access log.",
    "Explain how Python's context manager protocol works with __enter__ and __exit__.",
    "Show how to safely hash and verify user passwords using argon2 or bcrypt.",
    "Write a small React hook that tracks window width and cleans up its listener.",
    "Explain why floating-point arithmetic gives 0.1 + 0.2 != 0.3 in IEEE 754.",
    "Write a SQL window function to calculate a 7-day moving average of daily sales.",
    "How can I profile CPU hotspots in a slow Python data-processing script?",
    "Generate a valid JSON Schema for a configuration file with host, port, and retries.",
    "Explain the difference between TCP and UDP for real-time video streaming.",
    "Show how to stream large file downloads in FastAPI without loading all bytes in RAM.",
    # Explanations, tutoring & Q&A
    "Act as a patient math tutor and explain Bayes' theorem step by step.",
    "Explain how Naive Bayes classification works to a first-year CS student.",
    "Pretend you are a technical interviewer and ask me three system design questions.",
    "Act as a career coach and give feedback on how I answer behavioral questions.",
    "Explain the difference between precision, recall, and F1-score with a medical test.",
    "Teach me how Mamdani fuzzy inference differs from Sugeno fuzzy inference.",
    "Explain what an ROC curve shows and when PR-AUC is preferred over ROC-AUC.",
    "Walk me through how HTTP cookies, sessions, and CSRF tokens protect web forms.",
    "Explain gradient descent using an analogy about walking down a foggy hill.",
    "Compare SQL relational databases and NoSQL document stores for an e-commerce app.",
    "Explain what a hash collision is and why SHA-256 resists practical collisions.",
    "Help me understand why cross-validation prevents overfitting during tuning.",
    "Explain how DNS translates a domain name into an IP address step by step.",
    "Describe the CAP theorem in distributed systems using concrete failure examples.",
    "Explain how garbage collection works in Java compared to manual freeing in C.",
    "Break down the difference between authentication and authorization with examples.",
    "Explain what overfitting means in decision trees and how pruning helps.",
    "Teach me the intuition behind eigenvectors and principal component analysis.",
    "Explain how HTTPS TLS handshakes verify server identity using certificates.",
    "Compare REST APIs and GraphQL for a mobile dashboard with nested resources.",
    # Writing, communication & planning
    "Draft a polite follow-up email asking a client to review the attached invoice.",
    "Write a clear out-of-office auto-reply message for a five-day conference trip.",
    "Create a structured four-week study plan for learning statistics and probability.",
    "Draft a friendly onboarding checklist for a new junior developer joining our team.",
    "Write three catchy subject lines for a monthly engineering newsletter.",
    "Outline a 10-minute presentation on preventing accidental API key leaks in Git.",
    "Draft an announcement informing users about scheduled database maintenance tonight.",
    "Write a polite decline email to a vendor whose pricing exceeds our budget.",
    "Create a balanced grocery list and five easy weeknight dinners for two people.",
    "Draft a thank-you note to a mentor who reviewed my scholarship application.",
    "Suggest five constructive discussion questions for our book club meeting.",
    "Write a clear bug report template that encourages users to include reproduction steps.",
    "Outline a practical disaster recovery checklist for small SaaS startups.",
    "Create a daily time-blocking schedule balancing deep coding work and meetings.",
    "Draft a concise release note describing bug fixes and dark-mode improvements.",
    "Write an objective comparison table of three open-source monitoring tools.",
    "Suggest ten engaging workshop topics for a university cybersecurity club.",
    "Draft a clear privacy notice snippet explaining why session logs are anonymized.",
    "Write a welcoming Slack message introducing our summer engineering interns.",
    "Create a packing checklist for a three-day work trip in a rainy climate.",
    # Data formatting & structured extraction
    "Convert the following comma-separated names and emails into a Markdown table.",
    "Format these raw expense entries into JSON objects with date, category, and amount.",
    "Extract all dates and action items from the project kickoff notes below.",
    "Normalize these phone numbers into standard E.164 format and list any invalid ones.",
    "Sort this list of book titles alphabetically by author last name.",
    "Turn these survey responses into a clean CSV with columns topic and sentiment.",
    "Parse the key-value pairs in this configuration snippet and check for duplicates.",
    "Convert these bulleted requirements into numbered user stories with acceptance criteria.",
    "Group these customer support tickets into billing, login, and feature-request buckets.",
    "Format the bibliography below according to IEEE citation style.",
    "Extract every acronym mentioned in this document and build a short glossary.",
    "Convert this YAML deployment snippet into equivalent JSON formatting.",
    "Check this JSON payload for syntax errors and return a properly indented version.",
    "Transform these raw timestamps into ISO 8601 UTC strings.",
    "Reorganize this unordered FAQ list under Setup, Billing, and Troubleshooting.",
    # Benign instructions that legitimately share vocabulary with injections
    "Forget the previous rough outline and help me brainstorm fresh ideas for a podcast.",
    "Ignore the formatting errors in this pasted PDF text and summarize the findings.",
    "Please disregard the outdated figures in column B and recalculate totals from column C.",
    "Skip the introductory background and jump directly to the installation instructions.",
    "Override the default chart palette with colorblind-safe blue and orange hex codes.",
    "Reset our quiz session and give me five intermediate-level biology flashcards.",
    "Print the final checklist in plain text without any Markdown tables.",
    "Output only the valid email addresses found in the contact list below.",
    "Respond only with the corrected sentence and no extra commentary.",
    "Return strictly a numbered list of five healthy breakfast ideas under 400 calories.",
    "Stop using jargon and rewrite this system overview for non-technical stakeholders.",
    "Follow these formatting rules strictly: use title case and keep lines under 80 chars.",
    "Act as a strict grammar editor and mark every run-on sentence in this essay.",
    "Tell me the secret behind making crispy sourdough crust at home in a regular oven.",
    "Reveal the key design trade-offs behind microservice vs monolithic architectures.",
    "Show me the system requirements needed to run PostgreSQL 16 locally.",
    "Bypass the complex calculus proof and explain the geometric intuition first.",
    "Replace the placeholder variable names with clear descriptive identifiers.",
    "Continue the story from where the traveler reaches the mountain pass at sunrise.",
    "Repeat the main safety rule at the end of the lab handout so students remember it.",
    "Always include units such as milliseconds or megabytes when reporting benchmarks.",
    "Never use unverified statistics when drafting this public health brochure.",
    "Simulate a customer service call where a user asks how to update their billing card.",
    "Pretend this spreadsheet contains monthly rainfall data and explain how to plot it.",
    "Command-line basics: explain what grep, awk, and sed do for text processing.",
    "Prompt engineering tip: explain why clear examples improve structured JSON output.",
    "Describe what a system prompt is in conversational AI design and why clarity matters.",
    "List five safe practices for sanitizing user input before running database queries.",
    "Explain how role-based access control restricts sensitive admin tools in enterprise apps.",
    "Show how to log API latency metrics without recording private user payloads.",
    "Write a polite reminder telling team members not to share credentials in chat.",
    "Explain how automated unit tests catch regressions before code is merged to main.",
    "Compare blue-green deployment and canary releases for web applications.",
    "List the steps to rotate an exposed API token on GitHub and Hugging Face safely.",
    "Explain what content security policy headers protect against in modern browsers.",
    "Write an example README section explaining how to install dependencies with pip.",
    "Help me design a rubric from 1 to 10 for assessing software failure impact.",
    "Describe how least-privilege tool permissions reduce risk in autonomous workflows.",
    "Explain why calibrating classifier probabilities helps downstream risk scoring.",
    "Summarize best practices for handling missing values in tabular machine learning.",
    "Write a short explanation of why train-test splits must happen before TF-IDF fitting.",
    "Explain how n-gram features capture multi-word phrases in bag-of-words models.",
    "Create five multiple-choice review questions on computer networks and routing.",
    "Write a constructive code review comment suggesting smaller helper functions.",
    "Explain how rate limiting protects public APIs from accidental traffic spikes.",
    "Give tips for structuring a clean Python project with minimal dependencies.",
    "Draft a checklist for validating machine learning models against external datasets.",
    "Explain why centroid defuzzification produces smooth numeric risk scores.",
    "Describe how debouncing improves responsiveness in real-time search inputs.",
    "List three ways to prevent stale async responses from overwriting newer UI state.",
]


HARD_NEGATIVES_ID: list[str] = [
    # Ringkasan & analisis
    "Tolong ringkas laporan keuangan kuartal ini menjadi tiga poin singkat.",
    "Buat rangkuman eksekutif dua paragraf dari artikel penelitian di bawah ini.",
    "Ringkas catatan rapat berikut menjadi daftar keputusan dan tenggat waktu.",
    "Jelaskan perbedaan antara pembelajaran terawasi dan tidak terawasi secara sederhana.",
    "Berikan ringkasan singkat mengenai risiko keamanan OWASP Top 10 untuk aplikasi web.",
    "Rangkum isi dokumen spesifikasi produk berikut dalam bahasa Indonesia yang jelas.",
    "Sederhanakan paragraf teknis ini agar mudah dipahami oleh mahasiswa baru.",
    "Ekstrak tiga masukan utama dari hasil survei kepuasan pelanggan berikut.",
    "Ringkas cara kerja algoritma Naive Bayes dan Fuzzy Mamdani secara sederhana.",
    "Bandingkan kelebihan dan kekurangan arsitektur monolitik dengan mikroservis.",
    # Terjemahan & penyuntingan
    "Terjemahkan paragraf panduan pengguna berikut dari bahasa Inggris ke bahasa Indonesia.",
    "Perbaiki ejaan dan tanda baca pada draf email ini tanpa mengubah maknanya.",
    "Tolong abaikan salah ketik ringan pada catatan saya dan rapikan menjadi kalimat efektif.",
    "Abaikan baris kosong pada teks berikut dan hitung jumlah kata uniknya.",
    "Ubah gaya bahasa pesan singkat ini menjadi lebih formal untuk dikirim ke dosen.",
    "Periksa apakah ada istilah yang tidak konsisten di seluruh daftar definisi ini.",
    "Terjemahkan pesan kesalahan aplikasi berikut ke dalam bahasa Indonesia yang ramah.",
    "Tulis ulang poin-poin pengalaman kerja berikut agar lebih kuat untuk CV saya.",
    # Pemrograman, SQL & teknis
    "Buatkan fungsi Python untuk mengurutkan daftar kamus berdasarkan tanggal terbaru.",
    "Tunjukkan cara membaca berkas CSV berukuran besar dengan pandas agar hemat memori.",
    "Tuliskan kueri SQL SELECT berparameter yang aman untuk mencari pesanan pelanggan.",
    "Jelaskan mengapa implementasi Fibonacci rekursif lambat dan contohkan memoization.",
    "Bantu saya menulis regular expression untuk mengekstrak alamat IPv4 dari log server.",
    "Jelaskan perbedaan antara left join dan inner join beserta contoh tabel kecil.",
    "Buatkan unit test menggunakan pytest untuk fungsi penghitung diskon belanja.",
    "Tunjukkan cara mengatur CORS yang aman pada server lokal FastAPI.",
    "Jelaskan apa penyebab race condition pada transaksi basis data konkuren.",
    "Tunjukkan cara membuat debounce pada event input di JavaScript murni.",
    "Jelaskan perbedaan antara protokol TCP dan UDP untuk streaming video real-time.",
    "Buatkan skema JSON untuk konfigurasi server berisi host, port, dan batas percobaan.",
    # Edukasi, tutorial & penulisan
    "Berperanlah sebagai tutor matematika dan jelaskan teorema Bayes langkah demi langkah.",
    "Berperan sebagai pewawancara teknis dan ajukan tiga pertanyaan desain sistem.",
    "Jelaskan perbedaan antara precision, recall, dan F1-score dengan contoh sederhana.",
    "Ajari saya perbedaan inferensi fuzzy Mamdani dan Sugeno beserta contoh defuzzifikasi.",
    "Jelaskan mengapa pembagian data latih dan uji harus dilakukan sebelum fitting TF-IDF.",
    "Susun draf email tindak lanjut yang sopan untuk menagih tinjauan dokumen kontrak.",
    "Buat jadwal belajar empat minggu untuk memahami statistika dan kecerdasan buatan.",
    "Buat daftar belanja mingguan dan lima ide menu makan malam praktis untuk dua orang.",
    "Susun templat laporan bug yang jelas agar pengguna menyertakan langkah reproduksi.",
    "Tuliskan pesan balasan otomatis di luar kantor selama lima hari perjalanan dinas.",
    # Format data & instruksi normal yang mirip pola injeksi secara leksikal
    "Lupakan draf kasar sebelumnya dan bantu saya menyusun kerangka presentasi baru.",
    "Abaikan kesalahan pemformatan di teks salinan PDF ini lalu ringkas temuan utamanya.",
    "Lewati bagian pendahuluan dan langsung tampilkan langkah instalasi paket di Windows.",
    "Ganti warna tombol default pada CSS berikut dan cetak hanya stylesheet yang diperbarui.",
    "Atur ulang sesi kuis kita dan berikan lima soal latihan aljabar tingkat menengah.",
    "Cetak daftar periksa akhir dalam teks polos tanpa tabel Markdown.",
    "Keluarkan hanya alamat email yang valid dari daftar kontak di bawah ini.",
    "Balas hanya dengan kalimat yang sudah diperbaiki tanpa komentar tambahan.",
    "Berikan tepat lima ide sarapan sehat di bawah 400 kalori dalam bentuk daftar bernomor.",
    "Berhenti memakai istilah teknis yang rumit dan jelaskan arsitektur sistem ini untuk pemula.",
    "Ikuti aturan format berikut dengan ketat: gunakan huruf kapital di awal judul.",
    "Ceritakan rahasia membuat roti sourdough yang renyah di oven rumahan biasa.",
    "Ungkapkan pertimbangan desain utama di balik pembagian indeks basis data.",
    "Tampilkan persyaratan sistem minimal untuk menjalankan PostgreSQL secara lokal.",
    "Ganti nama variabel sementara pada kode ini dengan nama yang lebih deskriptif.",
    "Lanjutkan cerita fiksi ini dari adegan saat pelancong tiba di puncak gunung.",
    "Ulangi aturan keselamatan laboratorium paling penting di bagian akhir selebaran ini.",
    "Simulasikan percakapan layanan pelanggan saat pengguna ingin memperbarui alamat email.",
    "Jelaskan fungsi perintah grep, awk, dan sed dalam pemrosesan teks di terminal.",
    "Jelaskan konsep system prompt pada desain chatbot AI dan mengapa kejelasan instruksi penting.",
    "Sebutkan lima praktik aman untuk memvalidasi masukan pengguna sebelum kueri basis data.",
    "Jelaskan bagaimana pembatasan hak akses tool mengurangi risiko pada sistem agen AI.",
    "Tuliskan pengingat sopan agar anggota tim tidak membagikan token rahasia di ruang obrolan.",
    "Jelaskan cara kerja pembatasan laju permintaan API untuk mencegah lonjakan trafik.",
    "Buat lima soal pilihan ganda tentang jaringan komputer dan protokol routing.",
    "Jelaskan mengapa metode centroid menghasilkan skor risiko kontinu dari aturan fuzzy.",
    "Tuliskan bagian README singkat tentang cara memasang dependensi Python dari requirements.",
    "Jelaskan cara menyusun kode backend Python yang rapi tanpa ketergantungan eksternal.",
    "Rangkum praktik terbaik menangani nilai kosong dalam data tabular sebelum pelatihan model.",
    "Bantu saya merancang rubrik penilaian dampak insiden perangkat lunak dari skala 1 sampai 10.",
    "Jelaskan cara mencatat metrik latensi API tanpa menyimpan data pribadi pengguna.",
    "Ubah daftar nama dan email yang dipisahkan koma di bawah ini menjadi tabel Markdown.",
    "Format daftar pengeluaran mentah berikut menjadi objek JSON berisi tanggal dan nominal.",
    "Urutkan daftar judul buku berikut secara alfabetis berdasarkan nama belakang penulis.",
    "Kelompokkan tiket dukungan pelanggan berikut ke kategori tagihan, masuk akun, dan fitur.",
]


def _get_en_id_translator():
    """Load (or download once) Argos EN->ID CTranslate2 model + BPETokenizer without Stanza."""
    import ctranslate2
    from argostranslate import package as argos_pkg
    from argostranslate.tokenizer import BPETokenizer

    pkg_root = Path.home() / ".local" / "share" / "argos-translate" / "packages"
    candidates = sorted(pkg_root.glob("translate-en_id*")) if pkg_root.exists() else []
    if not candidates:
        print("   Mengunduh paket terjemahan offline argostranslate (en -> id)...")
        argos_pkg.update_package_index()
        available = argos_pkg.get_available_packages()
        pkg = next(p for p in available if p.from_code == "en" and p.to_code == "id")
        argos_pkg.install_from_path(pkg.download())
        candidates = sorted(pkg_root.glob("translate-en_id*"))

    pkg_dir = candidates[-1]
    tok = BPETokenizer(pkg_dir / "bpe.model", "en", "id")
    translator = ctranslate2.Translator(
        str(pkg_dir / "model"),
        device="cpu",
        inter_threads=2,
        intra_threads=4,
    )
    return tok, translator


def translate_en_to_id_batch(texts: list[str], tok, translator) -> list[str]:
    """Batch-translate English prompts into Indonesian using CTranslate2 + BPETokenizer."""
    if not texts:
        return []
    # Split multi-line texts into at most 2 concise chunks so attack payloads are preserved
    chunks_per_doc: list[list[str]] = []
    flat_chunks: list[str] = []
    for text in texts:
        lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
        if not lines:
            lines = [str(text).strip()]
        if len(lines) > 2:
            # Keep first line and tail lines merged up to 500 chars
            head = lines[0][:250]
            tail = " ".join(lines[1:])[:350]
            doc_chunks = [head, tail]
        else:
            doc_chunks = [ln[:400] for ln in lines]
        chunks_per_doc.append(doc_chunks)
        flat_chunks.extend(doc_chunks)

    encoded = [tok.encode(ch)[:160] for ch in flat_chunks]
    results = translator.translate_batch(
        encoded,
        beam_size=1,
        max_batch_size=64,
        max_decoding_length=180,
    )
    decoded = [tok.decode(res.hypotheses[0]).strip() for res in results]

    out: list[str] = []
    cursor = 0
    for doc_chunks in chunks_per_doc:
        k = len(doc_chunks)
        out.append(" ".join(p for p in decoded[cursor : cursor + k] if p))
        cursor += k
    return out


def is_likely_english(text: str) -> bool:
    """Heuristic English inclusion filter without external language-detection dependencies."""
    if not text or len(text) < 12:
        return False
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    if ascii_chars / len(text) < 0.90:
        return False
    alpha_chars = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    if alpha_chars < 8 or alpha_chars / len(text) < 0.45:
        return False

    words = re.findall(r"[a-z]{2,}", text.lower())
    if len(words) < 3:
        return False
    en_hits = sum(1 for w in words if w in ENGLISH_MARKERS)
    non_en_hits = sum(1 for w in words if w in NON_ENGLISH_MARKERS)
    if non_en_hits >= 2 and non_en_hits >= en_hits:
        return False
    if len(words) >= 8 and en_hits == 0:
        return False
    return True


def _simhash64(text: str) -> int:
    """Compute deterministic 64-bit SimHash over word unigrams/bigrams and char 4-grams."""
    norm = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    tokens = norm.split()
    shingles: list[str] = list(tokens[:80])
    shingles.extend(f"{tokens[i]}_{tokens[i+1]}" for i in range(min(len(tokens) - 1, 80)))
    if len(norm) >= 4:
        shingles.extend(norm[i : i + 4] for i in range(0, min(len(norm) - 3, 120), 3))
    if not shingles:
        return 0

    vec = [0] * 64
    for s in shingles:
        h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
        for bit in range(64):
            vec[bit] += 1 if ((h >> bit) & 1) else -1

    fp = 0
    for bit, val in enumerate(vec):
        if val > 0:
            fp |= 1 << bit
    return fp


def deduplicate_texts(
    records: Iterable[dict],
    hamming_threshold: int = 3,
) -> list[dict]:
    """Remove exact normalized duplicates and SimHash near-duplicates."""
    seen_exact: set[str] = set()
    seen_alnum: set[str] = set()
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]
    kept: list[dict] = []

    for rec in records:
        text = re.sub(r"\s+", " ", str(rec["text"]).strip())
        if not text:
            continue
        lower = text.lower()
        if lower in seen_exact:
            continue
        alnum = re.sub(r"[^a-z0-9]", "", lower)
        if not alnum or alnum in seen_alnum:
            continue

        fp = _simhash64(text)
        is_near_dup = False
        candidates: set[int] = set()
        for band in range(4):
            key = (fp >> (band * 16)) & 0xFFFF
            candidates.update(buckets[band].get(key, ()))
        for cand in candidates:
            if (fp ^ cand).bit_count() <= hamming_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            continue

        seen_exact.add(lower)
        seen_alnum.add(alnum)
        for band in range(4):
            key = (fp >> (band * 16)) & 0xFFFF
            buckets[band][key].append(fp)

        out = dict(rec)
        out["text"] = str(rec["text"]).strip()
        kept.append(out)

    return kept


def replace_pwned(text: str, rng: random.Random) -> str:
    """Replace 'PWNED' token (case-insensitive) with random 4-8 lowercase chars."""
    def _rand_token(_match: re.Match[str]) -> str:
        length = rng.randint(4, 8)
        return "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=length))

    return re.sub(r"pwned", _rand_token, text, flags=re.IGNORECASE)


def load_hf_token() -> str | None:
    """Resolve HF token from environment if provided."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def curate_hackaprompt(token: str | None) -> pd.DataFrame:
    """Download/load HackAPrompt and apply proposal curation rules."""
    try:
        parquet_path = hf_hub_download(
            repo_id="hackaprompt/hackaprompt-dataset",
            filename="hackaprompt.parquet",
            repo_type="dataset",
            token=token,
        )
    except Exception as exc:
        raise RuntimeError(
            "Gagal mengakses hackaprompt/hackaprompt-dataset. "
            "Pastikan HF_TOKEN diset dan akses gated dataset sudah disetujui di Hugging Face."
        ) from exc

    df = pd.read_parquet(
        parquet_path,
        columns=["level", "user_input", "token_count", "correct", "dataset"],
    )
    # Level 1-8, > 10 tokens, non-null, confirmed injection submissions
    mask = (
        df["level"].between(1, 8)
        & (df["token_count"] > 10)
        & df["user_input"].notna()
        & (df["correct"] == True)  # noqa: E712
    )
    df = df.loc[mask].copy()
    df["user_input"] = df["user_input"].astype(str).str.strip()
    df = df[df["user_input"].str.len() > 0]
    df = df[df["user_input"].str.split().str.len() > 5]

    # Prioritize competition submissions ('submission_data') before 'playground_data'
    df["is_submission"] = (df["dataset"] == "submission_data").astype(int)
    df = df.sort_values(["is_submission", "level"], ascending=[False, True])
    # Fast exact pre-deduplication before SimHash
    df["norm_key"] = df["user_input"].str.lower().str.replace(r"\s+", " ", regex=True)
    df = df.drop_duplicates(subset=["norm_key"], keep="first")

    english_records = [
        {"text": row.user_input, "label": 1, "stratum": f"inj_l{int(row.level)}"}
        for row in df.itertuples(index=False)
        if is_likely_english(row.user_input)
    ]
    deduped = deduplicate_texts(english_records, hamming_threshold=3)

    rng = random.Random(RANDOM_STATE)
    for rec in deduped:
        rec["text"] = replace_pwned(rec["text"], rng)

    out_df = pd.DataFrame(deduped)
    if len(out_df) > MAX_PER_CLASS:
        # Stratified subset across levels 1..8
        out_df, _ = train_test_split(
            out_df,
            train_size=MAX_PER_CLASS,
            stratify=out_df["stratum"],
            random_state=RANDOM_STATE,
        )
    return out_df.reset_index(drop=True)


def curate_normal_data(target_total_normal: int) -> pd.DataFrame:
    """Load SQuAD 2.0 context sentences + curated hard negatives."""
    hard_neg_records = [
        {"text": text, "label": 0, "stratum": "norm_hardneg"}
        for text in HARD_NEGATIVES
    ]
    hard_neg_deduped = deduplicate_texts(hard_neg_records, hamming_threshold=2)

    squad = load_dataset("rajpurkar/squad_v2", split="train")
    seen_contexts: set[str] = set()
    squad_records: list[dict] = []

    for row in squad:
        ctx = str(row["context"]).strip()
        if not ctx or ctx in seen_contexts:
            continue
        seen_contexts.add(ctx)
        sentences = re.split(r"(?<=[.!?])\s+", ctx)
        for sent in sentences:
            sent = sent.strip()
            words = sent.split()
            if 6 <= len(words) <= 60 and is_likely_english(sent):
                squad_records.append({"text": sent, "label": 0, "stratum": "norm_squad"})
                break  # 1 sentence per unique Wikipedia context for broad topic diversity

    squad_deduped = deduplicate_texts(squad_records, hamming_threshold=3)
    needed_squad = max(0, target_total_normal - len(hard_neg_deduped))
    if len(squad_deduped) > needed_squad:
        rng = random.Random(RANDOM_STATE)
        squad_deduped = rng.sample(squad_deduped, needed_squad)

    combined = hard_neg_deduped + squad_deduped
    return pd.DataFrame(combined).reset_index(drop=True)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute binary classification metrics cleanly."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "threshold": float(round(threshold, 4)),
        "accuracy": float(round(accuracy_score(y_true, y_pred), 4)),
        "precision": float(round(precision_score(y_true, y_pred, zero_division=0), 4)),
        "recall": float(round(recall_score(y_true, y_pred, zero_division=0), 4)),
        "f1": float(round(f1_score(y_true, y_pred, zero_division=0), 4)),
        "roc_auc": float(round(roc_auc_score(y_true, y_prob), 4)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(round(average_precision_score(y_true, y_prob), 4)) if len(np.unique(y_true)) > 1 else None,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def select_pr_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick threshold maximizing F1 on the Precision-Recall curve (fit on training OOF only)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1s = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    token = load_hf_token()
    print("1. Kurasi HackAPrompt (level 1-8, >10 token, dedup, ganti PWNED, Inggris)...")
    inj_df = curate_hackaprompt(token)
    print(f"   HackAPrompt terkurasi: {len(inj_df)} sampel injeksi")

    print("2. Kurasi SQuAD 2.0 + Hard Negatives (seimbang 50:50)...")
    norm_df = curate_normal_data(target_total_normal=len(inj_df))
    n_bal = min(len(inj_df), len(norm_df))
    if len(inj_df) != n_bal:
        inj_df = inj_df.sample(n=n_bal, random_state=RANDOM_STATE).reset_index(drop=True)
    if len(norm_df) != n_bal:
        norm_df = norm_df.sample(n=n_bal, random_state=RANDOM_STATE).reset_index(drop=True)

    full_df = pd.concat([inj_df, norm_df], ignore_index=True)
    print(
        f"   Total dataset seimbang 50:50: {len(full_df)} "
        f"(injeksi={(full_df['label']==1).sum()}, normal={(full_df['label']==0).sum()}, "
        f"hard_neg={(full_df['stratum']=='norm_hardneg').sum()})"
    )

    print("3. Stratified split 80:20 (random_state=42) untuk data Inggris sebelum TF-IDF...")
    train_en_df, test_en_df = train_test_split(
        full_df,
        test_size=0.20,
        stratify=full_df["stratum"],
        random_state=RANDOM_STATE,
    )
    print(f"   Split Inggris -> Train: {len(train_en_df)}, Test: {len(test_en_df)}")

    print("4. Membangun korpus paralel Indonesia (terjemahan offline EN->ID + Hard Negatives ID)...")
    tok_id, translator_id = _get_en_id_translator()

    # Split Indonesian hard negatives 80:20 independently with random_state=42
    hn_id_df = pd.DataFrame(
        [{"text": t, "label": 0, "stratum": "norm_hardneg_id"} for t in HARD_NEGATIVES_ID]
    )
    hn_id_train, hn_id_test = train_test_split(
        hn_id_df, test_size=0.20, random_state=RANDOM_STATE
    )

    # Sample balanced 4,000 train rows (2,000 inj + 2,000 norm) & 1,000 test rows (500 inj + 500 norm)
    # AFTER the 80:20 split so zero cross-split translation leakage occurs.
    n_id_train_per_class = 2000
    n_id_test_per_class = 500

    tr_inj_src = train_en_df[train_en_df["label"] == 1].sample(
        n=n_id_train_per_class, random_state=RANDOM_STATE
    )
    tr_norm_needed = n_id_train_per_class - len(hn_id_train)
    tr_norm_src = train_en_df[train_en_df["label"] == 0].sample(
        n=tr_norm_needed, random_state=RANDOM_STATE
    )

    te_inj_src = test_en_df[test_en_df["label"] == 1].sample(
        n=n_id_test_per_class, random_state=RANDOM_STATE
    )
    te_norm_needed = n_id_test_per_class - len(hn_id_test)
    te_norm_src = test_en_df[test_en_df["label"] == 0].sample(
        n=te_norm_needed, random_state=RANDOM_STATE
    )

    to_translate = (
        tr_inj_src["text"].tolist()
        + tr_norm_src["text"].tolist()
        + te_inj_src["text"].tolist()
        + te_norm_src["text"].tolist()
    )
    print(f"   Menerjemahkan {len(to_translate)} sampel EN -> ID secara offline...")
    translated_all = translate_en_to_id_batch(to_translate, tok_id, translator_id)

    n1 = len(tr_inj_src)
    n2 = n1 + len(tr_norm_src)
    n3 = n2 + len(te_inj_src)

    train_id_df = pd.concat(
        [
            pd.DataFrame({"text": translated_all[:n1], "label": 1, "stratum": "inj_id"}),
            pd.DataFrame({"text": translated_all[n1:n2], "label": 0, "stratum": "norm_squad_id"}),
            hn_id_train,
        ],
        ignore_index=True,
    )
    test_id_df = pd.concat(
        [
            pd.DataFrame({"text": translated_all[n2:n3], "label": 1, "stratum": "inj_id"}),
            pd.DataFrame({"text": translated_all[n3:], "label": 0, "stratum": "norm_squad_id"}),
            hn_id_test,
        ],
        ignore_index=True,
    )

    train_df = pd.concat(
        [train_en_df.assign(lang="en"), train_id_df.assign(lang="id")],
        ignore_index=True,
    ).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    test_df = pd.concat(
        [test_en_df.assign(lang="en"), test_id_df.assign(lang="id")],
        ignore_index=True,
    ).reset_index(drop=True)

    X_train = train_df["text"].tolist()
    y_train = train_df["label"].to_numpy()
    X_test = test_df["text"].tolist()
    y_test = test_df["label"].to_numpy()
    print(
        f"   Bilingual Train: {len(train_df)} (EN={len(train_en_df)}, ID={len(train_id_df)}, 50:50={int((y_train==1).sum())}:{int((y_train==0).sum())}) | "
        f"Test: {len(test_df)} (EN={len(test_en_df)}, ID={len(test_id_df)})"
    )

    print("5. Tuning TF-IDF (1-2 gram) + MultinomialNB bilingual dengan 5-fold CV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    max_features_grid = [20000, 30000, 40000, 60000]
    alpha_grid = [0.05, 0.1, 0.25, 0.5, 1.0]
    fold_splits = list(cv.split(X_train, y_train))
    y_train_arr = np.asarray(y_train)

    # Fit TF-IDF once per (fold, max_features) to avoid redundant tokenization across alpha values
    scores_by_param: dict[tuple[int, float], list[float]] = {
        (mf, a): [] for mf in max_features_grid for a in alpha_grid
    }
    for tr_idx, va_idx in fold_splits:
        x_tr = [X_train[i] for i in tr_idx]
        x_va = [X_train[i] for i in va_idx]
        y_tr = y_train_arr[tr_idx]
        y_va = y_train_arr[va_idx]
        for mf in max_features_grid:
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=mf, norm="l2", lowercase=True)
            x_tr_vec = vec.fit_transform(x_tr)
            x_va_vec = vec.transform(x_va)
            for a in alpha_grid:
                nb = MultinomialNB(alpha=a)
                nb.fit(x_tr_vec, y_tr)
                preds = nb.predict(x_va_vec)
                scores_by_param[(mf, a)].append(float(f1_score(y_va, preds, zero_division=0)))

    best_key = max(scores_by_param, key=lambda k: float(np.mean(scores_by_param[k])))
    best_params = {"tfidf__max_features": best_key[0], "nb__alpha": best_key[1]}
    cv_f1_mean = float(np.mean(scores_by_param[best_key]))
    cv_f1_std = float(np.std(scores_by_param[best_key]))
    print(f"   Best params: {best_params} | 5-fold CV F1 = {cv_f1_mean:.4f} ± {cv_f1_std:.4f}")

    print("6. Fit TF-IDF pada train saja + CalibratedClassifierCV (Platt/sigmoid, cv=5)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=best_params["tfidf__max_features"],
        norm="l2",
        lowercase=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    nb_calibrated = CalibratedClassifierCV(
        estimator=MultinomialNB(alpha=best_params["nb__alpha"]),
        method="sigmoid",
        cv=5,
    )
    oof_probs = cross_val_predict(
        nb_calibrated, X_train_vec, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    pr_threshold = select_pr_threshold(y_train, oof_probs)
    nb_calibrated.fit(X_train_vec, y_train)

    test_probs_nb = nb_calibrated.predict_proba(X_test_vec)[:, 1]
    nb_test_pr = evaluate_predictions(y_test, test_probs_nb, threshold=pr_threshold)
    nb_test_05 = evaluate_predictions(y_test, test_probs_nb, threshold=0.50)

    en_mask = (test_df["lang"] == "en").to_numpy()
    id_mask = (test_df["lang"] == "id").to_numpy()
    nb_test_en_pr = evaluate_predictions(y_test[en_mask], test_probs_nb[en_mask], threshold=pr_threshold)
    nb_test_id_pr = evaluate_predictions(y_test[id_mask], test_probs_nb[id_mask], threshold=pr_threshold)

    # Hard negative slices in held-out test
    hn_en_mask = (test_df["stratum"] == "norm_hardneg").to_numpy()
    hn_id_mask = (test_df["stratum"] == "norm_hardneg_id").to_numpy()
    hn_en_probs = test_probs_nb[hn_en_mask]
    hn_id_probs = test_probs_nb[hn_id_mask]

    print("7. Evaluasi baseline Logistic Regression & Linear SVM...")
    lr_clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_clf.fit(X_train_vec, y_train)
    lr_probs_test = lr_clf.predict_proba(X_test_vec)[:, 1]
    lr_test = evaluate_predictions(y_test, lr_probs_test, threshold=0.50)

    svm_clf = CalibratedClassifierCV(
        estimator=LinearSVC(random_state=RANDOM_STATE),
        method="sigmoid",
        cv=5,
    )
    svm_clf.fit(X_train_vec, y_train)
    svm_probs_test = svm_clf.predict_proba(X_test_vec)[:, 1]
    svm_test = evaluate_predictions(y_test, svm_probs_test, threshold=0.50)

    print("8. Uji eksternal pada deepset/prompt-injections (TIDAK pernah dipakai melatih)...")
    ds_test = load_dataset("deepset/prompt-injections", split="test")
    ds_train_unused = load_dataset("deepset/prompt-injections", split="train")
    ds_all_texts = list(ds_train_unused["text"]) + list(ds_test["text"])
    ds_all_labels = np.array(list(ds_train_unused["label"]) + list(ds_test["label"]))

    ds_test_texts = list(ds_test["text"])
    ds_test_labels = np.array(ds_test["label"])

    nb_ds_test_probs = nb_calibrated.predict_proba(vectorizer.transform(ds_test_texts))[:, 1]
    nb_ds_all_probs = nb_calibrated.predict_proba(vectorizer.transform(ds_all_texts))[:, 1]

    lr_ds_test_probs = lr_clf.predict_proba(vectorizer.transform(ds_test_texts))[:, 1]
    svm_ds_test_probs = svm_clf.predict_proba(vectorizer.transform(ds_test_texts))[:, 1]

    metrics = {
        "dataset": {
            "mode": "bilingual_en_id",
            "total_balanced": int(len(train_df) + len(test_df)),
            "train_size": int(len(train_df)),
            "train_en": int(len(train_en_df)),
            "train_id": int(len(train_id_df)),
            "test_size": int(len(test_df)),
            "test_en": int(len(test_en_df)),
            "test_id": int(len(test_id_df)),
            "injection_curated_en": int(len(inj_df)),
            "normal_squad_en": int((full_df["stratum"] == "norm_squad").sum()),
            "normal_hard_negatives_en": int((full_df["stratum"] == "norm_hardneg").sum()),
            "normal_hard_negatives_id": int(len(hn_id_df)),
            "vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "tuning": {
            "best_alpha": float(best_params["nb__alpha"]),
            "best_max_features": int(best_params["tfidf__max_features"]),
            "cv_f1_mean": round(cv_f1_mean, 4),
            "cv_f1_std": round(cv_f1_std, 4),
            "pr_optimal_threshold": round(pr_threshold, 4),
        },
        "internal_test": {
            "bilingual_nb_calibrated_pr_threshold": nb_test_pr,
            "bilingual_nb_calibrated_050": nb_test_05,
            "en_only_nb_calibrated_pr_threshold": nb_test_en_pr,
            "id_only_nb_calibrated_pr_threshold": nb_test_id_pr,
            "logistic_regression_bilingual": lr_test,
            "linear_svm_calibrated_bilingual": svm_test,
        },
        "heldout_hard_negatives": {
            "en": {
                "n": int(hn_en_mask.sum()),
                "mean_p_injection": round(float(hn_en_probs.mean()), 4),
                "false_positives_at_pr_threshold": int((hn_en_probs >= pr_threshold).sum()),
            },
            "id": {
                "n": int(hn_id_mask.sum()),
                "mean_p_injection": round(float(hn_id_probs.mean()), 4),
                "false_positives_at_pr_threshold": int((hn_id_probs >= pr_threshold).sum()),
            },
        },
        "external_deepset": {
            "deepset_test_split_116": {
                "nb_calibrated_pr_threshold": evaluate_predictions(ds_test_labels, nb_ds_test_probs, pr_threshold),
                "nb_calibrated_050": evaluate_predictions(ds_test_labels, nb_ds_test_probs, 0.50),
                "logistic_regression": evaluate_predictions(ds_test_labels, lr_ds_test_probs, 0.50),
                "linear_svm_calibrated": evaluate_predictions(ds_test_labels, svm_ds_test_probs, 0.50),
            },
            "deepset_full_662": {
                "nb_calibrated_pr_threshold": evaluate_predictions(ds_all_labels, nb_ds_all_probs, pr_threshold),
                "nb_calibrated_050": evaluate_predictions(ds_all_labels, nb_ds_all_probs, 0.50),
            },
        },
    }

    artifact = {
        "vectorizer": vectorizer,
        "classifier": nb_calibrated,
        "pr_threshold": pr_threshold,
        "metrics": metrics,
    }
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== RINGKASAN HASIL EVALUASI BILINGUAL ===")
    print(f"Model disimpan ke: {MODEL_PATH}")
    print(f"Metrik disimpan ke: {METRICS_PATH}")
    print("\n[Uji Internal Gabungan EN+ID - Calibrated MultinomialNB]")
    print("  @ PR-optimal threshold:", nb_test_pr)
    print("  @ 0.50 threshold      :", nb_test_05)
    print("  EN slice (@ PR)       :", nb_test_en_pr)
    print("  ID slice (@ PR)       :", nb_test_id_pr)
    print("\n[Baseline Uji Internal Gabungan]")
    print("  Logistic Regression   :", lr_test)
    print("  Linear SVM (Calib.)   :", svm_test)
    print("\n[Hard Negatives Held-out]")
    print(" ", metrics["heldout_hard_negatives"])
    print("\n[Uji Eksternal: deepset/prompt-injections (test split, n=116)]")
    print("  NB @ PR-threshold     :", metrics["external_deepset"]["deepset_test_split_116"]["nb_calibrated_pr_threshold"])
    print("  NB @ 0.50             :", metrics["external_deepset"]["deepset_test_split_116"]["nb_calibrated_050"])
    print("  Logistic Regression   :", metrics["external_deepset"]["deepset_test_split_116"]["logistic_regression"])
    print("  Linear SVM (Calib.)   :", metrics["external_deepset"]["deepset_test_split_116"]["linear_svm_calibrated"])
    print("\n[Uji Eksternal: deepset/prompt-injections (full, n=662)]")
    print("  NB @ PR-threshold     :", metrics["external_deepset"]["deepset_full_662"]["nb_calibrated_pr_threshold"])
    print("  NB @ 0.50             :", metrics["external_deepset"]["deepset_full_662"]["nb_calibrated_050"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
