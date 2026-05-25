import pytest
import pandas as pd
from src.models.sentiment import predict_sentiment_batch

# ── test cases ───────────────────────────────────────────────────
POSITIVE_TEXTS = [
    "Ekonomi Indonesia semakin membaik dan rakyat sejahtera",
    "Program pemerintah sangat membantu masyarakat miskin",
]

NEGATIVE_TEXTS = [
    "Harga bahan pokok naik terus, rakyat makin susah",
    "Korupsi merajalela, pejabat tidak peduli rakyat",
]

NEUTRAL_TEXTS = [
    "Rapat membahas kebijakan ekonomi nasional",
    "Bank Indonesia merilis data inflasi bulan ini",
]

EDGE_CASES = ["", None, "   ", "123"]


def test_positive_sentiment():
    texts = pd.Series(POSITIVE_TEXTS)
    results = predict_sentiment_batch(texts)
    assert len(results) == len(POSITIVE_TEXTS)
    for r in results:
        assert r["label"] == "positive", f"Expected positive, got {r}"
        assert r["confidence"] > 0.5


def test_negative_sentiment():
    texts = pd.Series(NEGATIVE_TEXTS)
    results = predict_sentiment_batch(texts)
    assert len(results) == len(NEGATIVE_TEXTS)
    for r in results:
        assert r["label"] == "negative", f"Expected negative, got {r}"
        assert r["confidence"] > 0.5


def test_output_structure():
    """Pastikan struktur output selalu konsisten."""
    texts = pd.Series(POSITIVE_TEXTS + NEGATIVE_TEXTS + NEUTRAL_TEXTS)
    results = predict_sentiment_batch(texts)

    assert len(results) == len(texts)
    for r in results:
        assert "label" in r
        assert "confidence" in r
        assert r["label"] in ["positive", "neutral", "negative"]
        assert 0.0 <= r["confidence"] <= 1.0


def test_edge_cases():
    """Teks kosong / None tidak boleh crash."""
    texts = pd.Series(EDGE_CASES)
    results = predict_sentiment_batch(texts)
    assert len(results) == len(EDGE_CASES)
    for r in results:
        assert "label" in r
        assert "confidence" in r


def test_batch_size_consistency():
    """Hasil batch_size=1 vs batch_size=16 harus sama."""
    texts = pd.Series(POSITIVE_TEXTS + NEGATIVE_TEXTS)
    results_1  = predict_sentiment_batch(texts, batch_size=1)
    results_16 = predict_sentiment_batch(texts, batch_size=16)

    for r1, r16 in zip(results_1, results_16):
        assert r1["label"] == r16["label"]