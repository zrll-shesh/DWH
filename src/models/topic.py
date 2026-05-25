# import pandas as pd
# from typing import List
# from src.utils.types import TopicDict

# def predict_topic(texts: pd.Series) -> List[TopicDict]:
    
#     label = "inflasi"
#     category = "Ekonomi Makro"
#     top_keywords = ["inflasi", "pembangunan"]
#     return [
#         {
#             "label": label,
#             "category": category,
#             "top_keywords": top_keywords
#         }
#     ]

import os
import pandas as pd
from typing import List
from core import log
from src.utils.types import TopicDict

import gensim
import gensim.corpora as corpora
from gensim.models import LdaModel, CoherenceModel
from nltk.tokenize import word_tokenize
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── konstanta ─────────────────────────────────────────────────────
_BASE_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR  = os.path.join(_BASE_DIR, "models", "topic")
MIN_TOPICS = 3
MAX_TOPICS = 15

# Stopwords Bahasa Indonesia
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "dalam", "tidak", "juga", "ada", "saya", "kita",
    "kami", "mereka", "dia", "kamu", "anda", "akan", "sudah", "sudah",
    "bisa", "bisa", "lebih", "atau", "tapi", "kalau", "karena", "seperti",
    "jadi", "bisa", "ya", "nya", "si", "pun", "lah", "lagi", "saja",
    "mau", "harus", "sangat", "sekali", "juga", "aja", "gak", "ga",
    "ngak", "nggak", "tak", "udah", "udh", "dah", "yg", "dgn", "utk",
    "tsb", "dsb", "dll", "dst", "via", "the", "is", "in", "of", "to",
    "a", "an", "and", "or", "for", "on", "at", "by"
}


# ── helper: tokenisasi ────────────────────────────────────────────
def _tokenize(text: str) -> List[str]:
    if not text or not isinstance(text, str):
        return []
    tokens = word_tokenize(text.lower())
    return [
        t for t in tokens
        if t.isalpha()           # hanya huruf, buang angka & simbol
        and len(t) > 2           # buang kata <= 2 karakter
        and t not in STOPWORDS_ID
    ]


# ── helper: cari n_topics optimal ────────────────────────────────
def _find_optimal_topics(
    corpus,
    dictionary,
    texts_tokenized: List[List[str]],
    min_k: int = MIN_TOPICS,
    max_k: int = MAX_TOPICS,
) -> tuple[int, LdaModel]:
    best_score  = -1.0
    best_k      = min_k
    best_model  = None

    for k in range(min_k, max_k + 1):
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            passes=10,
            random_state=42,
            per_word_topics=True,
        )
        coherence = CoherenceModel(
            model=model,
            texts=texts_tokenized,
            dictionary=dictionary,
            coherence="c_v",
        ).get_coherence()

        log.info(f"  k={k:2d} | coherence={coherence:.4f}")

        if coherence > best_score:
            best_score = coherence
            best_k     = k
            best_model = model

    log.info(f"Optimal topics: {best_k} (coherence={best_score:.4f})")
    return best_k, best_model


# ── load atau train model ─────────────────────────────────────────
def _load_or_train(texts: pd.Series) -> tuple[LdaModel, corpora.Dictionary, int]:
    lda_path  = os.path.join(MODEL_DIR, "lda.model")
    dict_path = os.path.join(MODEL_DIR, "dictionary.gensim")

    if os.path.exists(lda_path) and os.path.exists(dict_path):
        log.info(f"Loading topic model from local: {MODEL_DIR}")
        dictionary = corpora.Dictionary.load(dict_path)
        lda_model  = LdaModel.load(lda_path)
        return lda_model, dictionary, lda_model.num_topics

    log.info("Training LDA model from scratch...")
    os.makedirs(MODEL_DIR, exist_ok=True)

    texts_tokenized = [_tokenize(t) for t in texts]
    texts_tokenized = [t for t in texts_tokenized if t]  # buang yang kosong

    dictionary = corpora.Dictionary(texts_tokenized)
    dictionary.filter_extremes(no_below=2, no_above=0.9)  # buang kata terlalu jarang/umum
    corpus = [dictionary.doc2bow(t) for t in texts_tokenized]

    best_k, lda_model = _find_optimal_topics(corpus, dictionary, texts_tokenized)

    # Save
    lda_model.save(lda_path)
    dictionary.save(dict_path)
    log.info(f"Topic model saved to {MODEL_DIR}")

    return lda_model, dictionary, best_k


# ── label otomatis dari top keywords ─────────────────────────────
def _auto_label(keywords: List[str]) -> tuple[str, str]:
    """
    Assign label dan kategori berdasarkan keyword dominan.
    Bisa dikembangkan lebih lanjut sesuai domain.
    """
    keyword_set = set(keywords)

    rules = [
        ({"inflasi", "harga", "naik", "turun", "bahan", "pokok"},        "Inflasi & Harga",     "Ekonomi Makro"),
        ({"kerja", "pengangguran", "phk", "buruh", "gaji", "upah"},      "Ketenagakerjaan",     "Ekonomi Mikro"),
        ({"miskin", "kemiskinan", "bantuan", "sosial", "subsidi"},        "Kemiskinan & Sosial", "Kesejahteraan"),
        ({"pajak", "apbn", "anggaran", "belanja", "fiskal"},              "Fiskal & Pajak",      "Ekonomi Makro"),
        ({"rupiah", "dolar", "kurs", "nilai", "tukar", "bank"},           "Moneter & Kurs",      "Ekonomi Makro"),
        ({"investasi", "modal", "saham", "pasar", "bursa"},               "Investasi & Pasar",   "Keuangan"),
        ({"pangan", "beras", "pangan", "petani", "pertanian"},            "Pangan & Pertanian",  "Sektor Riil"),
        ({"energi", "bbm", "listrik", "minyak", "gas"},                   "Energi",              "Sektor Riil"),
        ({"utang", "hutang", "pinjaman", "kredit", "cicilan"},            "Utang & Kredit",      "Keuangan"),
        ({"korupsi", "pejabat", "pemerintah", "kebijakan", "politik"},    "Kebijakan & Politik", "Politik"),
    ]

    for keyword_rule, label, category in rules:
        if keyword_rule & keyword_set:
            return label, category

    return "Lainnya", "Umum"


# ── inisialisasi model saat modul diimport ────────────────────────
# Perlu data untuk training — defer ke saat pertama kali predict dipanggil
_lda_model:  LdaModel | None           = None
_dictionary: corpora.Dictionary | None = None
_num_topics: int                       = 0


# ── fungsi utama ──────────────────────────────────────────────────
def predict_topic(texts: pd.Series) -> List[TopicDict]:
    global _lda_model, _dictionary, _num_topics

    if _lda_model is None:
        _lda_model, _dictionary, _num_topics = _load_or_train(texts)

    output: List[TopicDict] = []

    for text in texts:
        tokens = _tokenize(str(text) if text else "")
        if not tokens:
            output.append({
                "label": "Tidak Terklasifikasi",
                "category": "Umum",
                "top_keywords": []
            })
            continue

        bow = _dictionary.doc2bow(tokens)
        topic_dist = _lda_model.get_document_topics(bow)

        if not topic_dist:
            output.append({
                "label": "Tidak Terklasifikasi",
                "category": "Umum",
                "top_keywords": []
            })
            continue

        # Ambil topic dengan probabilitas tertinggi
        best_topic_id = max(topic_dist, key=lambda x: x[1])[0]
        top_keywords  = [
            word for word, _ in _lda_model.show_topic(best_topic_id, topn=10)
        ]

        label, category = _auto_label(top_keywords)
        output.append({
            "label": label,
            "category": category,
            "top_keywords": top_keywords[:5]  # simpan 5 keyword teratas
        })

    return output