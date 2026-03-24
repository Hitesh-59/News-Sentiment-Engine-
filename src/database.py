"""Database utilities for the news sentiment trading engine."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import Boolean, Column, Date, DateTime, Float, Integer, MetaData, String, Text, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "news_sentiment.db"
DB_URL = f"sqlite:///{DB_PATH}"

metadata = MetaData()
Base = declarative_base(metadata=metadata)


class Article(Base):
    """SQLAlchemy model for scraped articles."""

    __tablename__ = "articles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String)
    headline = Column(Text)
    body_summary = Column(Text)
    source = Column(String)
    source_type = Column(String)
    url = Column(Text)
    published_at = Column(DateTime)
    scraped_at = Column(DateTime)
    publication_lag_hours = Column(Float)
    is_duplicate = Column(Boolean, default=False)
    clean_text = Column(Text)
    vader_score = Column(Float)
    finbert_score = Column(Float)
    finbert_label = Column(String)
    ensemble_score = Column(Float)


class Signal(Base):
    """SQLAlchemy model for generated signals."""

    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String)
    signal_date = Column(Date)
    raw_sentiment = Column(Float)
    z_score = Column(Float)
    signal = Column(String)
    news_volume = Column(Integer)
    volume_filter_passed = Column(Boolean)


class BacktestResult(Base):
    """SQLAlchemy model for backtest results."""

    __tablename__ = "backtest_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String)
    trade_date = Column(Date)
    signal = Column(String)
    entry_price = Column(Float)
    exit_price_1d = Column(Float)
    exit_price_3d = Column(Float)
    return_1d = Column(Float)
    return_3d = Column(Float)
    transaction_cost = Column(Float, default=0.001)
    net_return_1d = Column(Float)
    net_return_3d = Column(Float)


def get_engine() -> Engine:
    """Create and return SQLAlchemy engine for SQLite.

    Returns:
        Engine: SQLAlchemy engine.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(DB_URL, future=True)


def create_all_tables() -> None:
    """Create all database tables if they do not exist."""
    engine = get_engine()
    Base.metadata.create_all(engine)


def _insert_df(df: pd.DataFrame, table_name: str) -> None:
    """Insert a DataFrame into a target database table.

    Args:
        df: Input rows.
        table_name: Destination table name.
    """
    if df.empty:
        logger.warning("Skipped insert: empty dataframe for %s", table_name)
        return
    payload = df.copy()
    with get_engine().begin() as conn:
        payload.to_sql(table_name, conn, if_exists="append", index=False)


def insert_articles(df: pd.DataFrame) -> None:
    """Insert article rows into the articles table.

    Args:
        df: Articles DataFrame.
    """
    _insert_df(df, "articles")


def insert_signals(df: pd.DataFrame) -> None:
    """Insert signal rows into the signals table.

    Args:
        df: Signals DataFrame.
    """
    _insert_df(df, "signals")


def insert_backtest_results(df: pd.DataFrame) -> None:
    """Insert backtest rows into backtest_results table.

    Args:
        df: Backtest DataFrame.
    """
    _insert_df(df, "backtest_results")


def fetch_articles(
    ticker: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch article rows with optional filters.

    Args:
        ticker: Optional ticker filter.
        start_date: Optional inclusive start date in YYYY-MM-DD.
        end_date: Optional inclusive end date in YYYY-MM-DD.

    Returns:
        pd.DataFrame: Filtered articles.
    """
    engine = get_engine()
    Session = sessionmaker(bind=engine, future=True)
    with Session() as session:
        stmt = select(Article)
        if ticker:
            stmt = stmt.where(Article.ticker == ticker)
        if start_date:
            stmt = stmt.where(Article.published_at >= datetime.fromisoformat(start_date))
        if end_date:
            stmt = stmt.where(Article.published_at <= datetime.fromisoformat(end_date))
        rows = session.execute(stmt).scalars().all()

    records = [r.__dict__ for r in rows]
    for rec in records:
        rec.pop("_sa_instance_state", None)
    return pd.DataFrame(records)
