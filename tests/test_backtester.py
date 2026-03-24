"""Unit tests for backtester."""

from __future__ import annotations

import pandas as pd

from src.backtester import Backtester


def _prices() -> pd.DataFrame:
    return pd.DataFrame({"trade_date": pd.date_range("2026-01-01", periods=10, freq="D"), "ticker": ["AAPL"] * 10, "close": [100, 101, 102, 103, 104, 103, 105, 107, 108, 110]})


def _signals() -> pd.DataFrame:
    return pd.DataFrame({"ticker": ["AAPL", "AAPL"], "signal_date": ["2026-01-02", "2026-01-04"], "raw_sentiment": [0.6, -0.7], "z_score": [2.0, -2.1], "signal": ["LONG", "SHORT"], "news_volume": [10, 12], "volume_filter_passed": [True, True]})


def test_forward_returns_calculation() -> None:
    """Ensure forward return columns are present."""
    assert {"return_1d", "return_3d"}.issubset(set(Backtester().compute_forward_returns(_prices()).columns))


def test_transaction_cost_applied() -> None:
    """Ensure net returns subtract transaction costs."""
    out = Backtester(transaction_cost=0.01).run_backtest(_signals(), _prices())
    assert (out["net_return_1d"] <= out["return_1d"]).all()


def test_sharpe_ratio_positive_returns() -> None:
    """Sharpe should be positive for positive returns."""
    m = Backtester().compute_metrics(pd.DataFrame({"net_return_1d": [0.01, 0.02, 0.015], "return_1d": [0.01, 0.02, 0.015]}))
    assert m["sharpe"] > 0


def test_permutation_test_returns_pvalue() -> None:
    """Permutation test should return p-value field."""
    out = Backtester().run_permutation_test(pd.DataFrame({"net_return_1d": [0.01, -0.01, 0.02, 0.0], "return_1d": [0.01, -0.01, 0.02, 0.0]}), n_permutations=100)
    assert "p_value" in out
