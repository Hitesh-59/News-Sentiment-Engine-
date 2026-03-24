"""Feature engineering for sentiment models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


class FeatureEngineer:
    """Feature engineering helper class."""

    def __init__(self) -> None:
        """Initialize vectorizer and Word2Vec params."""
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.word2vec = None

    def fit_tfidf(self, texts: List[str]) -> None:
        """Fit and persist TF-IDF vectorizer."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.vectorizer.fit(texts)
        joblib.dump(self.vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")

    def transform_tfidf(self, texts: List[str]):
        """Transform text using fitted TF-IDF."""
        return self.vectorizer.transform(texts)

    def train_word2vec(self, tokenised_texts: List[List[str]]) -> None:
        """Train and persist Word2Vec model."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.word2vec = Word2Vec(sentences=tokenised_texts, vector_size=100, window=5, min_count=2, workers=4, seed=42)
        self.word2vec.save(str(MODELS_DIR / "word2vec.model"))
        for token in ["earnings", "buyback", "crash"]:
            if token in self.word2vec.wv:
                logger.info("Similar to %s: %s", token, self.word2vec.wv.most_similar(token, topn=10))

    def get_doc_embedding(self, tokens: List[str]) -> np.ndarray:
        """Average token vectors into a single document vector."""
        if self.word2vec is None:
            return np.zeros(100)
        vectors = [self.word2vec.wv[t] for t in tokens if t in self.word2vec.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(100)

    def add_meta_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append metadata features used by downstream models."""
        out = df.copy()
        out["headline_length"] = out["headline"].fillna("").str.len()
        out["word_count"] = out["clean_text"].fillna("").str.split().map(len)
        out["has_number"] = out["headline"].fillna("").str.contains(r"\\d", regex=True)
        out["exclamation_count"] = out["headline"].fillna("").str.count("!")
        out["question_count"] = out["headline"].fillna("").str.count(r"\\?")
        out["source_type_encoded"] = out["source_type"].map({"institutional": 1, "social": 0}).fillna(0)
        out["published_at"] = pd.to_datetime(out["published_at"], errors="coerce")
        out["hour_of_day"] = out["published_at"].dt.hour.fillna(0).astype(int)
        if "publication_lag_hours" not in out.columns:
            out["publication_lag_hours"] = 0.0
        return out
