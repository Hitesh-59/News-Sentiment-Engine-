"""Streamlit dashboard for news sentiment trading signals."""

from __future__ import annotations

import streamlit as st
import pandas as pd

from src.backtester import Backtester
from src.database import fetch_articles
from src.signal_generator import SignalGenerator


@st.cache_data
def load_articles() -> pd.DataFrame:
    """Load article rows from SQLite."""
    return fetch_articles()


def main() -> None:
    """Render dashboard UI and charts."""
    st.set_page_config(page_title="News Sentiment Trading Signal Engine", layout="wide")
    st.title("News Sentiment Trading Signal Engine")
    articles = load_articles()
    if articles.empty:
        st.error("No data in database. Run pipeline first.")
        return

    tickers = sorted(articles["ticker"].dropna().unique().tolist())
    chosen = st.sidebar.multiselect("choose tickers", tickers, default=tickers[:3])
    model_choice = st.sidebar.radio("model selector", ["VADER", "FinBERT", "Ensemble"], index=2)
    z = st.sidebar.slider("z-score threshold", 0.5, 3.0, 1.5)
    use_volume_filter = st.sidebar.checkbox("apply volume filter", value=True)

    score_col = {"VADER": "vader_score", "FinBERT": "finbert_score", "Ensemble": "ensemble_score"}[model_choice]
    df = articles.copy()
    df = df[df["ticker"].isin(chosen)]
    if score_col != "ensemble_score":
        df["ensemble_score"] = df[score_col].fillna(0.0)

    signals = SignalGenerator(z_threshold=z).generate_signals(df)
    if not use_volume_filter:
        signals["volume_filter_passed"] = True

    bt = Backtester()
    prices = bt.fetch_price_data(chosen, str(pd.to_datetime(df["published_at"]).min().date()), str(pd.to_datetime(df["published_at"]).max().date()))
    results = bt.run_backtest(signals, prices)
    metrics = bt.compute_metrics(results)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total signals fired", int((signals["signal"] != "HOLD").sum()))
    c2.metric("Hit rate %", f"{metrics['hit_rate']*100:.2f}")
    c3.metric("Sharpe ratio", f"{metrics['sharpe']:.2f}")
    c4.metric("Max drawdown %", f"{metrics['max_drawdown']*100:.2f}")

    st.dataframe(results.head(100), use_container_width=True)


if __name__ == "__main__":
    main()
