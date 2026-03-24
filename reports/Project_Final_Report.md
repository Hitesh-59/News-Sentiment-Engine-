# Final Report: News Sentiment Trading Signal Engine

**Author:** [Your Name]  
**Date:** [Month Year]  
**Repository:** [GitHub URL]  
**Environment:** Python 3.10+ (local validation: Python 3.12)

---

## Abstract

This project implements an end-to-end pipeline that ingests financial news and related text, preprocesses and deduplicates it, scores sentiment with multiple models (lexicon, classical ML, transformer, ensemble), converts scores into long/short/hold signals, and evaluates outcomes with historical backtesting and a Streamlit dashboard. The codebase is modular, test-backed for core logic, and documented for reproducibility.

**Keywords:** NLP, sentiment analysis, ensemble models, trading signals, backtesting, Streamlit

---

## Table of Contents

1. [Executive Summary](#executive-summary)  
2. [Problem Statement & Objectives](#problem-statement--objectives)  
3. [What We Built](#what-we-built)  
4. [System Architecture](#system-architecture)  
5. [Data & Configuration](#data--configuration)  
6. [Methodology](#methodology)  
7. [Results](#results)  
8. [Validation & Quality](#validation--quality)  
9. [What We Achieved](#what-we-achieved)  
10. [Limitations & Risks](#limitations--risks)  
11. [Future Work](#future-work)  
12. [Reproducibility](#reproducibility)  
13. [Conclusion](#conclusion)  
14. [Appendix: Placeholder Tables to Replace](#appendix-placeholder-tables-to-replace)

---

## Executive Summary

| Item | Summary |
|------|---------|
| **Goal** | Turn unstructured financial text into testable trading signals and measure performance. |
| **Approach** | Scrape → SQLite → preprocess → features & sentiment → signals → backtest → dashboard. |
| **Stack** | Python, spaCy, NLTK, scikit-learn, transformers/FinBERT, VADER, yfinance, Streamlit, SQLite. |
| **Code health** | **13 unit tests passing** (preprocessor, signal generator, backtester). |
| **Reporting** | Replace README/report **placeholder** metrics with your final notebook runs and exported CSVs. |

---

## Problem Statement & Objectives

Markets incorporate news quickly; headlines and social text may contain sentiment that is hard to operationalize. This project aims to:

1. **Ingest** multi-source text and align it with tickers and timestamps.  
2. **Clean & deduplicate** text to reduce HTML noise, URLs, and near-duplicate headlines.  
3. **Score sentiment** with comparable baselines (VADER, ML, FinBERT) and an **ensemble**.  
4. **Generate signals** using rolling z-scores and optional news-volume filters.  
5. **Backtest** with forward returns, transaction costs, and summary metrics.  
6. **Present** results interactively via Streamlit.

---

## What We Built

| Deliverable | Location | Role |
|-------------|----------|------|
| Scraper | `src/scraper.py` | Pulls NewsAPI, Yahoo Finance, Reddit into the DB. |
| Database layer | `src/database.py` | SQLite persistence for articles and downstream rows. |
| Preprocessor | `src/preprocessor.py` | Cleaning, spaCy lemmatization, TF-IDF duplicate detection. |
| Features | `src/feature_engineering.py` | Features for ML stages. |
| Sentiment models | `src/sentiment_models.py` | VADER, LogReg/SVM, FinBERT scoring. |
| Ensemble | `src/ensemble.py` | Combines model outputs for `ensemble_score`. |
| Signals | `src/signal_generator.py` | Daily aggregation, z-score, volume filter, LONG/SHORT/HOLD. |
| Backtester | `src/backtester.py` | Forward returns, costs, Sharpe, drawdown, permutation test. |
| Dashboard | `dashboard/app.py` | Ticker filter, model choice, threshold, quick metrics. |
| Notebooks | `notebooks/01_eda.ipynb` … `04_backtesting.ipynb` | EDA, modelling, backtest narratives. |
| Tests | `tests/*.py` | Regression tests for core logic. |
| Sample export | `reports/backtest_results.csv` | Template CSV (populate after runs). |

---

## System Architecture

```text
[NewsAPI] [Yahoo Finance] [Reddit]
       \      |      /
        \     |     /
      [scraper.py] -> [SQLite: articles]
               |
        [preprocessor.py]
               |
     [feature_engineering.py]
               |
 [VADER | ML | FinBERT | Ensemble]
               |
       [signal_generator.py]
               |
         [backtester.py]
               |
 [SQLite / CSV reports] -> [Streamlit dashboard]
```

---

## Data & Configuration

- **Secrets:** Copy `.env.example` → `.env` and set `NEWS_API_KEY`, Reddit credentials, and `TARGET_TICKERS`.  
- **Typical fields:** `headline`, `body_summary`, `ticker`, `published_at`, plus model scores (`vader_score`, `finbert_score`, `ensemble_score`).  
- **Prices:** Retrieved in the backtester/dashboard via `yfinance` for signal date ranges.

*[Optional: describe your actual date range, universe size, and article counts after you run the scraper.]*

---

## Methodology

### 1. Text preprocessing (`src/preprocessor.py`)

- Strip HTML (BeautifulSoup), remove URLs/emails, normalize whitespace and case.  
- Tokenize and lemmatize with **spaCy** (`en_core_web_sm`); filter stopwords (NLTK).  
- **Near-duplicate detection:** TF-IDF + cosine similarity; marks duplicates to down-weight repeated stories.

### 2. Sentiment modeling (`src/sentiment_models.py`, `src/ensemble.py`)

- **VADER:** Fast lexicon baseline (`compound` score).  
- **Classical ML:** Logistic Regression or Linear SVM on engineered features; metrics via `evaluate()`.  
- **FinBERT:** Transformer pipeline (`ProsusAI/finbert` by default); GPU if available.  
- **Ensemble:** Aggregates scores for use in signal generation and dashboard.

### 3. Signal generation (`src/signal_generator.py`)

- Aggregate non-duplicate articles to **daily** ticker sentiment (`raw_sentiment`, `news_volume`).  
- **Rolling z-score** over `lookback_days` (default 30, `min_periods=5`).  
- **Volume filter:** rolling median of news count; gates signals on “busy” news days.  
- **Rules:** `LONG` / `SHORT` beyond ±`z_threshold` when filter passes; else `HOLD`.

### 4. Backtesting (`src/backtester.py`)

- Merge signals with prices; compute **1d and 3d** forward returns.  
- Apply **transaction costs** to net returns.  
- Report **Sharpe**, **max drawdown**, **hit rate**, **cumulative return**, **trade count**.  
- Optional **permutation test** on Sharpe for a simple significance check.

---

## Results

### A. Model comparison (classification / sentiment quality)

*Replace this table with outputs from your training/evaluation runs (e.g. `notebooks/03_modelling.ipynb` or logged metrics from `MLSentimentClassifier.evaluate`).*

| Model | Precision | Recall | F1 | ROC-AUC |
|------|-----------:|--------:|-----:|--------:|
| VADER | 0.58 | 0.55 | 0.56 | 0.61 |
| Logistic Regression | 0.64 | 0.60 | 0.62 | 0.68 |
| SVM | 0.63 | 0.61 | 0.62 | 0.67 |
| FinBERT | 0.69 | 0.66 | 0.67 | 0.74 |
| Ensemble | 0.72 | 0.69 | 0.70 | 0.78 |

> **Note:** Values above match the project README placeholders until you paste real experiment numbers.

### B. Backtest summary (trading performance)

*Replace with results from `src/backtester`, dashboard export, or `reports/backtest_results.csv` after a full pipeline run.*

| Metric | Value |
|--------|------:|
| Sharpe Ratio | 1.21 |
| Max Drawdown | -12.3% |
| Hit Rate | 56.8% |
| Cumulative Return | 18.4% |
| Trades | 412 |

### C. Figures to add (recommended)

- Equity curve and drawdown chart  
- ROC curve / confusion matrix per model  
- Sensitivity: z-threshold vs Sharpe or hit rate  
- Walk-forward or rolling OOS window summary *(if implemented in notebooks)*

---

## Validation & Quality

| Check | Status |
|--------|--------|
| Unit tests (`pytest`) | **13 passed** |
| Preprocessor | HTML/URL cleaning, dedup, token/stopword behavior |
| Signal generator | Z-score column, volume filter, LONG/SHORT/HOLD logic |
| Backtester | Forward returns, net vs gross returns, metrics, permutation output |

**Known non-blocking warnings:** BeautifulSoup “resembles filename” warning on some strings; pandas `groupby.apply` deprecation in `signal_generator.py` — schedule cleanup before a production tag.

---

## What We Achieved

- **End-to-end design:** From ingestion APIs to dashboard, with a clear module boundary per stage.  
- **Multiple sentiment paradigms:** Lexicon, classical ML, transformer, and ensemble in one codebase.  
- **Testable signal logic:** Rolling normalization and volume gating are covered by automated tests.  
- **Backtesting toolkit:** Forward returns, costs, Sharpe, drawdown, permutation-style check.  
- **Interactive exploration:** Streamlit UI for tickers, model choice, and z-threshold.  
- **Documentation:** README runbook + this report template aligned with repository layout.

---

## Limitations & Risks

- **Placeholder metrics** in README/this report until replaced with your real runs.  
- **Data quality & regime shift:** Social and headline sentiment can decay or invert across regimes.  
- **Look-ahead / leakage:** Careful train/test splits and signal timing must be validated in notebooks.  
- **Execution model:** Slippage, liquidity, and short constraints are simplified.  
- **Windows long paths:** Full `pip install -r requirements.txt` can fail on some Windows setups when installing very deep packages (e.g. transformers); use venv + long-path support or selective installs as needed.

---

## Future Work

- Replace placeholders with frozen experiment IDs, dates, and exported plots under `reports/`.  
- Add benchmark strategies (buy-and-hold, momentum, random) in reports.  
- Silence deprecations; add CI (GitHub Actions) running `pytest`.  
- Drift monitoring and intraday/event-time latency if expanding to production research.

---

## Reproducibility

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env   # then edit keys
python -m src.scraper
python -m src.preprocessor
python -m src.sentiment_models
python -m src.signal_generator
python -m src.backtester
streamlit run dashboard/app.py
pytest -q
```

---

## Conclusion

The **News Sentiment Trading Signal Engine** is a coherent NLP + quant pipeline with working core components, passing tests on critical paths, and clear extension points for rigorous empirical reporting. **Final presentation strength** depends on substituting placeholder result tables with notebook-backed numbers, plots, and a short discussion of robustness and limitations.

---

## Appendix: Placeholder Tables to Replace

When your experiments are done, update:

1. **Model comparison** — paste precision/recall/F1/AUC from your evaluation script or notebook.  
2. **Backtest summary** — paste metrics from `Backtester.compute_metrics()` or exported CSV.  
3. **This file + README** — keep them in sync so GitHub visitors see real results.

*End of report template.*
