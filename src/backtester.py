"""Backtesting utilities for sentiment trading signals."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import yfinance as yf


class Backtester:
    """Run signal backtests and summary analytics."""

    def __init__(self, transaction_cost: float = 0.001) -> None:
        """Initialize backtester."""
        self.transaction_cost = transaction_cost

    def fetch_price_data(self, tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """Download historical price data."""
        raw = yf.download(tickers, start=start_date, end=end_date, progress=False, auto_adjust=True)
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
        return close.reset_index().melt(id_vars=["Date"], var_name="ticker", value_name="close").rename(columns={"Date": "trade_date"})

    def compute_forward_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute 1D and 3D forward returns."""
        out = prices.copy().sort_values(["ticker", "trade_date"])
        out["exit_price_1d"] = out.groupby("ticker")["close"].shift(-1)
        out["exit_price_3d"] = out.groupby("ticker")["close"].shift(-3)
        out["return_1d"] = (out["exit_price_1d"] - out["close"]) / out["close"]
        out["return_3d"] = (out["exit_price_3d"] - out["close"]) / out["close"]
        return out

    def run_backtest(self, signals_df: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
        """Merge signals with returns and compute net performance."""
        prices = self.compute_forward_returns(prices_df)
        signals = signals_df.copy()
        signals["signal_date"] = pd.to_datetime(signals["signal_date"]).dt.normalize()
        prices["trade_date"] = pd.to_datetime(prices["trade_date"]).dt.normalize()
        merged = signals.merge(prices, left_on=["ticker", "signal_date"], right_on=["ticker", "trade_date"], how="left")
        merged = merged[merged["signal"].isin(["LONG", "SHORT"])].copy()
        direction = np.where(merged["signal"] == "LONG", 1.0, -1.0)
        merged["return_1d"] = direction * merged["return_1d"]
        merged["return_3d"] = direction * merged["return_3d"]
        merged["transaction_cost"] = self.transaction_cost
        merged["net_return_1d"] = merged["return_1d"] - self.transaction_cost
        merged["net_return_3d"] = merged["return_3d"] - self.transaction_cost
        return merged[["ticker", "trade_date", "signal", "close", "exit_price_1d", "exit_price_3d", "return_1d", "return_3d", "transaction_cost", "net_return_1d", "net_return_3d"]].rename(columns={"close": "entry_price"})

    def walk_forward_backtest(self, sentiment_df: pd.DataFrame, prices_df: pd.DataFrame, train_window: int = 60, step_size: int = 10) -> pd.DataFrame:
        """Run walk-forward backtest with rolling threshold calibration."""
        out_rows = []
        s = sentiment_df.copy().sort_values("signal_date")
        unique_dates = sorted(pd.to_datetime(s["signal_date"]).dt.normalize().unique())
        for i in range(0, max(0, len(unique_dates) - train_window - step_size + 1), step_size):
            train_dates = unique_dates[i:i + train_window]
            test_dates = unique_dates[i + train_window:i + train_window + step_size]
            train_df = s[pd.to_datetime(s["signal_date"]).dt.normalize().isin(train_dates)].copy()
            test_df = s[pd.to_datetime(s["signal_date"]).dt.normalize().isin(test_dates)].copy()
            if train_df.empty or test_df.empty:
                continue
            thr = float(train_df["z_score"].abs().quantile(0.75)) if "z_score" in train_df.columns else 1.5
            test_df["signal"] = "HOLD"
            test_df.loc[test_df["z_score"] > thr, "signal"] = "LONG"
            test_df.loc[test_df["z_score"] < -thr, "signal"] = "SHORT"
            out_rows.append(self.run_backtest(test_df, prices_df))
        return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()

    def compute_metrics(self, results_df: pd.DataFrame) -> Dict[str, float]:
        """Compute strategy-level performance metrics."""
        if results_df.empty:
            return {"sharpe": 0.0, "max_drawdown": 0.0, "hit_rate": 0.0, "cumulative_return": 0.0, "trades": 0, "buy_and_hold": 0.0}
        rets = results_df["net_return_1d"].fillna(0.0)
        sharpe = np.sqrt(252) * rets.mean() / (rets.std(ddof=0) + 1e-12)
        curve = (1 + rets).cumprod(); peak = curve.cummax(); drawdown = (curve - peak) / peak
        return {"sharpe": float(sharpe), "max_drawdown": float(drawdown.min()), "hit_rate": float((rets > 0).mean()), "cumulative_return": float(curve.iloc[-1] - 1), "trades": int(len(results_df)), "buy_and_hold": float(results_df["return_1d"].fillna(0.0).mean())}

    def run_permutation_test(self, results_df: pd.DataFrame, n_permutations: int = 1000) -> Dict[str, float]:
        """Run permutation significance test on Sharpe ratio."""
        if results_df.empty:
            return {"observed_sharpe": 0.0, "p_value": 1.0, "significant": False}
        observed = self.compute_metrics(results_df)["sharpe"]
        rng = np.random.default_rng(42)
        base = results_df["net_return_1d"].fillna(0.0).to_numpy()
        vals = []
        for _ in range(n_permutations):
            shuffled = rng.permutation(base)
            vals.append(np.sqrt(252) * shuffled.mean() / (shuffled.std(ddof=0) + 1e-12))
        p = float((np.array(vals) >= observed).mean()); sig = p < 0.05
        print(f"Observed Sharpe: {observed:.4f} | p-value: {p:.4f} | Significant: {sig}")
        return {"observed_sharpe": float(observed), "p_value": p, "significant": sig}


if __name__ == "__main__":
    print("Backtester module ready.")
