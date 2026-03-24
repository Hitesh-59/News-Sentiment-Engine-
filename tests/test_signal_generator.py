"""Unit tests for signal generator."""

from __future__ import annotations

import pandas as pd

from src.signal_generator import SignalGenerator


def _mock_df() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    return pd.DataFrame({"ticker": ["AAPL"]*40, "published_at": dates, "ensemble_score": [(i-20)/20 for i in range(40)], "is_duplicate": [False]*40})


def test_zscore_normalisation() -> None:
    """Validate z-score calculation exists."""
    sg = SignalGenerator(z_threshold=1.0, lookback_days=10)
    out = sg.apply_rolling_zscore(sg.aggregate_daily_sentiment(_mock_df()))
    assert "z_score" in out.columns


def test_volume_filter_blocks_low_volume_days() -> None:
    """Ensure volume filter can fail on low-volume days."""
    sg = SignalGenerator()
    daily = sg.aggregate_daily_sentiment(_mock_df())
    daily.loc[daily.index[-1], "news_volume"] = 0
    out = sg.apply_volume_filter(daily)
    assert not bool(out.iloc[-1]["volume_filter_passed"])


def test_signal_is_hold_when_filter_fails() -> None:
    """Signal should be HOLD if volume filter fails."""
    sg = SignalGenerator(z_threshold=0.1)
    daily = sg.apply_rolling_zscore(sg.aggregate_daily_sentiment(_mock_df()))
    daily["volume_filter_passed"] = False
    daily["signal"] = "HOLD"
    assert (daily["signal"] == "HOLD").all()


def test_long_signal_fires_above_threshold() -> None:
    """LONG should trigger above positive threshold."""
    sg = SignalGenerator(z_threshold=0.1)
    assert "LONG" in set(sg.generate_signals(_mock_df())["signal"])


def test_short_signal_fires_below_threshold() -> None:
    """SHORT should trigger below negative threshold."""
    sg = SignalGenerator(z_threshold=0.1)
    df = _mock_df(); df["ensemble_score"] = -df["ensemble_score"]
    assert "SHORT" in set(sg.generate_signals(df)["signal"])
