"""Text preprocessing and deduplication module."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Dict, List

import nltk
import numpy as np
import pandas as pd
import spacy
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger(__name__)
nltk.download("stopwords", quiet=True)


class TextPreprocessor:
    """Text processing pipeline using regex, spaCy, and TF-IDF."""

    def __init__(self) -> None:
        """Initialize NLP resources."""
        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words("english"))

    def clean_text(self, text: str) -> str:
        """Clean raw text."""
        raw = text or ""
        no_html = BeautifulSoup(raw, "html.parser").get_text(" ")
        no_urls = re.sub(r"https?://\S+|www\.\S+", " ", no_html)
        no_email = re.sub(r"\S+@\S+", " ", no_urls)
        alpha_num = re.sub(r"[^a-zA-Z0-9\s]", " ", no_email)
        return re.sub(r"\s+", " ", alpha_num).strip().lower()

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract selected entities from text."""
        doc = self.nlp(text or "")
        out = {"ORG": [], "PERSON": [], "GPE": []}
        for ent in doc.ents:
            if ent.label_ in out:
                out[ent.label_].append(ent.text)
        return out

    def tokenise_and_lemmatise(self, text: str) -> List[str]:
        """Tokenize and lemmatize text with stopword filtering."""
        doc = self.nlp(text or "")
        return [t.lemma_.lower() for t in doc if not t.is_stop and not t.is_punct and t.lemma_.strip() and t.lemma_.lower() not in self.stop_words]

    def deduplicate(self, df: pd.DataFrame, threshold: float = 0.85) -> pd.DataFrame:
        """Flag near-duplicate headlines using TF-IDF cosine similarity."""
        out = df.copy()
        if out.empty:
            out["is_duplicate"] = False
            return out
        out = out.sort_values("published_at").reset_index(drop=True)
        mat = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(out["headline"].fillna("").astype(str).tolist())
        sim = cosine_similarity(mat)
        duplicate_mask = np.zeros(len(out), dtype=bool)
        for i in range(len(out)):
            if duplicate_mask[i]:
                continue
            for j in range(i + 1, len(out)):
                if sim[i, j] > threshold:
                    duplicate_mask[j] = True
        out["is_duplicate"] = duplicate_mask
        removed = int(duplicate_mask.sum())
        pct = (removed / max(len(out), 1)) * 100
        print(f"Removed {removed} duplicates ({pct:.2f}% of corpus)")
        return out

    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run full preprocessing flow."""
        out = df.copy()
        out["headline"] = out["headline"].fillna("")
        out["body_summary"] = out["body_summary"].fillna("")
        out["clean_text"] = (out["headline"] + " " + out["body_summary"]).map(self.clean_text)
        out["tokens"] = out["clean_text"].map(self.tokenise_and_lemmatise)
        out = self.deduplicate(out)
        now = datetime.now(timezone.utc)
        out["published_at"] = pd.to_datetime(out["published_at"], utc=True, errors="coerce")
        out["publication_lag_hours"] = (now - out["published_at"]).dt.total_seconds() / 3600.0
        out["publication_lag_hours"] = out["publication_lag_hours"].clip(lower=0.0)
        return out


if __name__ == "__main__":
    from src.database import fetch_articles, insert_articles

    articles = fetch_articles()
    if not articles.empty:
        processed = TextPreprocessor().preprocess_dataframe(articles)
        insert_articles(processed)
