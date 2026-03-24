"""Ensemble sentiment meta-model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


class EnsembleScorer:
    """Stacking-style ensemble scorer."""

    def __init__(self) -> None:
        """Initialize meta classifier."""
        self.meta = LogisticRegression(max_iter=500, random_state=42)

    def build_meta_features(self, df: pd.DataFrame) -> np.ndarray:
        """Build matrix used by meta-classifier.

        Args:
            df: Feature dataframe.

        Returns:
            np.ndarray: Meta feature matrix.
        """
        cols = ["vader_score", "finbert_score", "logreg_proba_positive", "source_type_encoded", "publication_lag_hours", "headline_length", "word_count"]
        return df.copy()[cols].fillna(0.0).to_numpy()

    def fit(self, df_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Fit and save the ensemble meta-model.

        Args:
            df_train: Training dataframe.
            y_train: Binary labels.
        """
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        X = self.build_meta_features(df_train)
        self.meta.fit(X, y_train)
        joblib.dump(self.meta, MODELS_DIR / "ensemble_model.pkl")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict positive class probabilities.

        Args:
            df: Feature dataframe.

        Returns:
            np.ndarray: Positive probabilities.
        """
        X = self.build_meta_features(df)
        return self.meta.predict_proba(X)[:, 1]

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append mapped ensemble score in [-1, 1].

        Args:
            df: Input dataframe.

        Returns:
            pd.DataFrame: Scored dataframe.
        """
        out = df.copy()
        probs = self.predict(out)
        out["ensemble_score"] = 2.0 * probs - 1.0
        return out
