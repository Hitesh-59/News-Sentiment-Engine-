"""News collectors for NewsAPI, Yahoo Finance, and Reddit."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import praw
import yfinance as yf
from dotenv import load_dotenv
from newsapi import NewsApiClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TICKER_TO_NAME = {"AAPL": "Apple", "TSLA": "Tesla", "NVDA": "NVIDIA", "MSFT": "Microsoft", "AMZN": "Amazon", "GOOGL": "Alphabet", "META": "Meta", "NFLX": "Netflix", "AMD": "AMD", "JPM": "JPMorgan"}


def _standardize_row(row: Dict[str, object]) -> Dict[str, object]:
    """Build a standardized article record."""
    now = datetime.now(timezone.utc)
    pub = row.get("published_at") or now
    if isinstance(pub, str):
        pub = datetime.fromisoformat(pub.replace("Z", "+00:00"))
    lag = max((now - pub).total_seconds() / 3600.0, 0.0)
    return {"ticker": row.get("ticker", ""), "headline": row.get("headline", ""), "body_summary": row.get("body_summary", ""), "source": row.get("source", ""), "source_type": row.get("source_type", ""), "url": row.get("url", ""), "published_at": pub, "scraped_at": now, "publication_lag_hours": lag, "is_duplicate": False, "clean_text": None, "vader_score": None, "finbert_score": None, "finbert_label": None, "ensemble_score": None}


class NewsAPICollector:
    """Collector for NewsAPI headlines."""

    def __init__(self, api_key: str, tickers: List[str]) -> None:
        """Initialize NewsAPI collector."""
        self.tickers = tickers
        self.client = NewsApiClient(api_key=api_key)

    def fetch_headlines(self, days_back: int = 90) -> pd.DataFrame:
        """Fetch NewsAPI headlines for each ticker."""
        results = []
        start_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).date().isoformat()
        for ticker in self.tickers:
            query = f'{ticker} OR {TICKER_TO_NAME.get(ticker, ticker)} stock earnings'
            try:
                response = self.client.get_everything(q=query, language="en", from_param=start_date, sort_by="publishedAt", page_size=100)
                for article in response.get("articles", []):
                    results.append(_standardize_row({"ticker": ticker, "headline": article.get("title", ""), "body_summary": article.get("description", ""), "source": "newsapi", "source_type": "institutional", "url": article.get("url", ""), "published_at": article.get("publishedAt", datetime.now(timezone.utc).isoformat())}))
                time.sleep(0.5)
            except Exception as exc:
                logger.error("NewsAPI fetch failed for %s: %s", ticker, exc)
        return pd.DataFrame(results)


class RedditCollector:
    """Collector for Reddit posts."""

    def __init__(self, client_id: str, client_secret: str, user_agent: str, tickers: List[str]) -> None:
        """Initialize Reddit collector."""
        self.tickers = tickers
        self.reddit = praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)

    def fetch_posts(self, subreddit: str = "wallstreetbets", limit: int = 500, days_back: int = 90) -> pd.DataFrame:
        """Fetch ticker-relevant Reddit posts."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=days_back)
        rows = []
        try:
            posts = self.reddit.subreddit(subreddit).new(limit=limit)
            for post in posts:
                published_at = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                if published_at < cutoff:
                    continue
                text = f"{post.title} {post.selftext}".upper()
                matched = [t for t in self.tickers if t in text]
                for ticker in matched:
                    rows.append(_standardize_row({"ticker": ticker, "headline": post.title, "body_summary": post.selftext, "source": "reddit", "source_type": "social", "url": f"https://reddit.com{post.permalink}", "published_at": published_at}))
                time.sleep(0.1)
        except Exception as exc:
            logger.error("Reddit fetch failed: %s", exc)
        return pd.DataFrame(rows)


class YahooFinanceCollector:
    """Collector for Yahoo Finance news."""

    def __init__(self, tickers: List[str]) -> None:
        """Initialize Yahoo collector."""
        self.tickers = tickers

    def fetch_news(self) -> pd.DataFrame:
        """Fetch recent Yahoo Finance stories."""
        rows = []
        for ticker in self.tickers:
            try:
                news_items = yf.Ticker(ticker).news or []
                for item in news_items:
                    published_at = datetime.fromtimestamp(item.get("providerPublishTime", time.time()), tz=timezone.utc)
                    rows.append(_standardize_row({"ticker": ticker, "headline": item.get("title", ""), "body_summary": item.get("summary", ""), "source": "yahoo", "source_type": "institutional", "url": item.get("link", ""), "published_at": published_at}))
                time.sleep(0.2)
            except Exception as exc:
                logger.error("Yahoo fetch failed for %s: %s", ticker, exc)
        return pd.DataFrame(rows)


def run_all_collectors(config: dict) -> pd.DataFrame:
    """Run all enabled collectors and return concatenated results."""
    tickers = config.get("tickers", [])
    frames = []
    if config.get("news_api_key"):
        frames.append(NewsAPICollector(config["news_api_key"], tickers).fetch_headlines())
    else:
        logger.warning("NEWS_API_KEY missing. Skipping NewsAPI collector.")

    if config.get("reddit_client_id") and config.get("reddit_client_secret") and config.get("reddit_user_agent"):
        frames.append(RedditCollector(config["reddit_client_id"], config["reddit_client_secret"], config["reddit_user_agent"], tickers).fetch_posts())
    else:
        logger.warning("Reddit credentials missing. Skipping Reddit collector.")

    frames.append(YahooFinanceCollector(tickers).fetch_news())
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if combined.empty:
        return combined
    combined = combined.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    (RAW_DIR / f"raw_news_{stamp}.json").write_text(combined.to_json(orient="records", date_format="iso", indent=2), encoding="utf-8")
    return combined


def _load_config() -> dict:
    """Load environment config for collectors."""
    load_dotenv()
    tickers = [t.strip().upper() for t in os.getenv("TARGET_TICKERS", "AAPL,TSLA,NVDA").split(",") if t.strip()]
    return {"news_api_key": os.getenv("NEWS_API_KEY", ""), "reddit_client_id": os.getenv("REDDIT_CLIENT_ID", ""), "reddit_client_secret": os.getenv("REDDIT_CLIENT_SECRET", ""), "reddit_user_agent": os.getenv("REDDIT_USER_AGENT", "NewsBot/1.0"), "tickers": tickers}


if __name__ == "__main__":
    from src.database import create_all_tables, insert_articles

    cfg = _load_config()
    df = run_all_collectors(cfg)
    create_all_tables()
    if not df.empty:
        insert_articles(df)
