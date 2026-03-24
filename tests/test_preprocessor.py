"""Unit tests for text preprocessing."""

from __future__ import annotations

import pandas as pd

from src.preprocessor import TextPreprocessor


def test_clean_text_removes_html() -> None:
    """Ensure HTML tags are removed."""
    p = TextPreprocessor()
    assert "<" not in p.clean_text("<b>Apple</b> rallies")


def test_clean_text_removes_urls() -> None:
    """Ensure URLs are removed."""
    p = TextPreprocessor()
    assert "http" not in p.clean_text("Read https://example.com now")


def test_deduplicate_marks_near_identical() -> None:
    """Ensure near-identical headlines are flagged."""
    p = TextPreprocessor()
    df = pd.DataFrame({"headline": ["Tesla beats earnings estimates", "Tesla beats earnings estimate", "Microsoft launches update"], "published_at": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])})
    out = p.deduplicate(df, threshold=0.5)
    assert out["is_duplicate"].sum() >= 1


def test_tokenise_removes_stopwords() -> None:
    """Ensure stopwords are filtered from tokens."""
    p = TextPreprocessor()
    tokens = p.tokenise_and_lemmatise("the stock is going up quickly")
    assert "the" not in tokens
