"""Sentiment models: VADER, classical ML, and FinBERT."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_fscore_support, roc_auc_score
from sklearn.svm import LinearSVC
from tqdm import tqdm
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


class VADERScorer:
    """VADER sentiment scorer."""

    def __init__(self) -> None:
        """Initialize VADER analyzer."""
        self.analyzer = SentimentIntensityAnalyzer()

    def score(self, text: str) -> float:
        """Score text with VADER compound polarity."""
        return float(self.analyzer.polarity_scores(text or "")["compound"])

    def score_dataframe(self, df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:
        """Score a DataFrame and append vader_score."""
        out = df.copy()
        out["vader_score"] = out[text_col].fillna("").map(self.score)
        return out


class MLSentimentClassifier:
    """Classical machine-learning sentiment classifier."""

    def __init__(self, model_type: str = "logreg") -> None:
        """Create ML classifier."""
        self.model_type = model_type
        self.model = LogisticRegression(max_iter=1000, C=1.0, random_state=42) if model_type == "logreg" else LinearSVC(C=1.0, random_state=42)

    def train(self, X_train, y_train) -> None:
        """Train and persist the classifier."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.model.fit(X_train, y_train)
        joblib.dump(self.model, MODELS_DIR / f"{self.model_type}_model.pkl")

    def predict_proba(self, X) -> np.ndarray:
        """Return positive class score/probability."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        return 1.0 / (1.0 + np.exp(-self.model.decision_function(X)))

    def evaluate(self, X_test, y_test) -> Dict[str, float]:
        """Evaluate model using common classification metrics."""
        probs = self.predict_proba(X_test)
        preds = (probs >= 0.5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
        roc_auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
        logger.info("\n%s", classification_report(y_test, preds, zero_division=0))
        return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "roc_auc": float(roc_auc)}


class FinBERTScorer:
    """FinBERT transformer sentiment scorer."""

    def __init__(self, model_name: str = "ProsusAI/finbert") -> None:
        """Initialize transformer pipeline."""
        self.pipe = pipeline("text-classification", model=model_name, device=0 if torch.cuda.is_available() else -1)

    def score(self, text: str) -> Dict[str, float]:
        """Score one text with FinBERT."""
        pred = self.pipe(text[:512])[0]
        label = pred["label"].lower()
        score = float(pred["score"])
        signed = score if label == "positive" else (-score if label == "negative" else 0.0)
        return {"label": label, "score": signed}

    def score_dataframe(self, df: pd.DataFrame, text_col: str = "clean_text", batch_size: int = 32) -> pd.DataFrame:
        """Score DataFrame texts with FinBERT."""
        out = df.copy()
        labels = []
        scores = []
        texts = out[text_col].fillna("").astype(str).tolist()
        for i in tqdm(range(0, len(texts), batch_size), desc="Scoring FinBERT"):
            preds = self.pipe([t[:512] for t in texts[i:i + batch_size]])
            for p in preds:
                label = p["label"].lower()
                raw = float(p["score"])
                labels.append(label)
                scores.append(raw if label == "positive" else (-raw if label == "negative" else 0.0))
        out["finbert_label"] = labels
        out["finbert_score"] = scores
        return out


def evaluate_all_models(df_test: pd.DataFrame, y_true: pd.Series) -> pd.DataFrame:
    """Evaluate VADER, FinBERT, and ensemble score columns."""
    rows = []
    for name, col in [("VADER", "vader_score"), ("FinBERT", "finbert_score"), ("Ensemble", "ensemble_score")]:
        if col not in df_test.columns:
            continue
        probs = (df_test[col].fillna(0).to_numpy() + 1.0) / 2.0
        preds = (probs >= 0.5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", zero_division=0)
        roc_auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else 0.5
        rows.append({"model": name, "precision": precision, "recall": recall, "f1": f1, "roc_auc": roc_auc})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Sentiment module ready.")
