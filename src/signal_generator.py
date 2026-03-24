"""Trading signal generation from sentiment scores."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SignalGenerator:
    """Generate LONG/SHORT/HOLD signals from sentiment."""

    def __init__(self, z_threshold: float = 1.5, lookback_days: int = 30) -> None:
        """Initialize signal generation config."""
        self.z_threshold = z_threshold
        self.lookback_days = lookback_days

    def aggregate_daily_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate article-level sentiment to daily ticker level."""
        out = df.copy()
        out = out[~out["is_duplicate"].fillna(False)].copy()
        out["signal_date"] = pd.to_datetime(out["published_at"]).dt.date
        return out.groupby(["ticker", "signal_date"], as_index=False).agg(raw_sentiment=("ensemble_score", "mean"), news_volume=("ensemble_score", "size"))

    def apply_rolling_zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply rolling z-score normalization by ticker."""
        out = df.copy().sort_values(["ticker", "signal_date"])
        def _z(g: pd.DataFrame) -> pd.DataFrame:
            g2 = g.copy()
            roll_mean = g2["raw_sentiment"].rolling(self.lookback_days, min_periods=5).mean()
            roll_std = g2["raw_sentiment"].rolling(self.lookback_days, min_periods=5).std(ddof=0)
            g2["z_score"] = (g2["raw_sentiment"] - roll_mean) / roll_std.replace(0, np.nan)
            return g2
        return out.groupby("ticker", group_keys=False).apply(_z).reset_index(drop=True)

    def apply_volume_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag days passing rolling news-volume median filter."""
        out = df.copy().sort_values(["ticker", "signal_date"])
        def _vf(g: pd.DataFrame) -> pd.DataFrame:
            g2 = g.copy()
            med = g2["news_volume"].rolling(30, min_periods=5).median()
            g2["volume_filter_passed"] = g2["news_volume"] >= med.fillna(g2["news_volume"])
            return g2
        return out.groupby("ticker", group_keys=False).apply(_vf).reset_index(drop=True)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate LONG/SHORT/HOLD signal rows."""
        base = self.aggregate_daily_sentiment(df) if "raw_sentiment" not in df.columns else df.copy()
        z_df = self.apply_rolling_zscore(base)
        out = self.apply_volume_filter(z_df)
        out["signal"] = "HOLD"
        out.loc[(out["z_score"] > self.z_threshold) & (out["volume_filter_passed"]), "signal"] = "LONG"
        out.loc[(out["z_score"] < -self.z_threshold) & (out["volume_filter_passed"]), "signal"] = "SHORT"
        return out[["ticker", "signal_date", "raw_sentiment", "z_score", "signal", "news_volume", "volume_filter_passed"]].copy()


if __name__ == "__main__":
    from src.database import fetch_articles, insert_signals
    articles = fetch_articles()
    if not articles.empty:
        insert_signals(SignalGenerator().generate_signals(articles))
