# Final Project Report: News Sentiment Trading Signal Engine

## Executive Summary

This project builds an end-to-end NLP + quantitative research pipeline that transforms unstructured financial news into testable long/short trading signals. The workflow integrates data ingestion, text preprocessing, multi-model sentiment scoring, signal generation, and historical backtesting, with outputs exposed through a Streamlit dashboard.

At the current stage, the codebase is operational for core tested components:
- Unit test status: **13 passed**
- Coverage includes preprocessing, signal logic, and backtesting utility behavior
- Model and backtest performance values below are current project placeholders from the repository and should be replaced with final experiment outputs before submission/publication

## Problem Statement and Objectives

Financial markets react rapidly to information. News headlines and social media streams can contain predictive sentiment signals, but these sources are noisy and difficult to convert into robust, tradable rules.

This project addresses that challenge with the following objectives:
- Collect and store market-relevant textual data from multiple public sources
- Clean and deduplicate text to reduce noise and repeated headlines
- Estimate sentiment with multiple approaches and combine them in an ensemble
- Convert sentiment into structured trading signals with risk filters
- Evaluate strategy behavior using reproducible backtesting metrics

## System Architecture

The implemented architecture follows this flow:

1. **Data ingestion** (`src/scraper.py`)
2. **Storage** (`src/database.py`, SQLite tables)
3. **Preprocessing and deduplication** (`src/preprocessor.py`)
4. **Feature engineering and sentiment modeling** (`src/feature_engineering.py`, `src/sentiment_models.py`, `src/ensemble.py`)
5. **Signal generation** (`src/signal_generator.py`)
6. **Backtesting and evaluation** (`src/backtester.py`)
7. **Visualization layer** (`dashboard/app.py`)

Supporting assets:
- Exploratory and modeling notebooks: `notebooks/01_eda.ipynb` to `notebooks/04_backtesting.ipynb`
- Unit tests: `tests/test_preprocessor.py`, `tests/test_signal_generator.py`, `tests/test_backtester.py`

## Data Sources and Scope

Configured sources in the project:
- News API feeds (headline/body level text)
- Reddit discussions (social sentiment proxy)
- Yahoo Finance (price series for return/backtest computation)

Typical schema fields used in downstream steps include:
- Text: `headline`, `body_summary`
- Metadata: `ticker`, `published_at`
- Sentiment/Signals: `ensemble_score`, `z_score`, `signal`

## Methodology

## 1) Text Processing and Deduplication (`src/preprocessor.py`)

The preprocessing stage applies:
- HTML stripping
- URL and email removal
- Non-alphanumeric cleanup
- Tokenization + lemmatization (spaCy)
- Stopword filtering (NLTK)
- Near-duplicate detection using TF-IDF cosine similarity

Why this matters:
- Reduces sparse/noisy tokens
- Prevents repeated headline clusters from overweighting sentiment
- Produces cleaner features for model stages

## 2) Sentiment Modeling (`src/sentiment_models.py`, `src/ensemble.py`)

The system is designed to compare and combine:
- Lexicon baseline (VADER)
- Classical ML models (e.g., Logistic Regression, SVM)
- Transformer baseline (FinBERT)
- Ensemble score aggregation for final signal input

This design balances:
- Interpretability (lexicon/classical models)
- Expressiveness (transformer-based understanding)
- Stability (ensemble smoothing)

## 3) Signal Generation (`src/signal_generator.py`)

Signal logic includes:
- Daily ticker-level aggregation of article sentiment
- Rolling z-score normalization (lookback-aware standardization)
- Rolling median-based news volume filter
- Rule mapping:
  - `LONG` when z-score exceeds positive threshold and volume condition passes
  - `SHORT` when z-score is below negative threshold and volume condition passes
  - `HOLD` otherwise

## 4) Backtesting (`src/backtester.py`)

The backtester computes:
- Forward returns (1-day and 3-day horizons)
- Direction-adjusted strategy returns for long/short positions
- Transaction-cost-adjusted net returns
- Summary metrics:
  - Sharpe ratio
  - Max drawdown
  - Hit rate
  - Cumulative return
  - Trade count
- Permutation test utility for significance estimation

## Validation and Test Status

Automated tests currently validate:
- Text cleaning, token behavior, and duplicate marking (`tests/test_preprocessor.py`)
- Z-score/volume filter mechanics and signal outcomes (`tests/test_signal_generator.py`)
- Forward return calculations, cost application, metric shape, and permutation output (`tests/test_backtester.py`)

Current status:
- **13 tests passed**

Note:
- Existing warnings (BeautifulSoup locator warning and pandas groupby apply deprecation warning) do not currently break behavior but should be cleaned in a future maintenance pass.

## Current Experimental Results (Repository Placeholders)

## Model Comparison (placeholder)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| VADER | 0.58 | 0.55 | 0.56 | 0.61 |
| Logistic Regression | 0.64 | 0.60 | 0.62 | 0.68 |
| SVM | 0.63 | 0.61 | 0.62 | 0.67 |
| FinBERT | 0.69 | 0.66 | 0.67 | 0.74 |
| Ensemble | 0.72 | 0.69 | 0.70 | 0.78 |

## Backtest Summary (placeholder)

| Metric | Value |
|---|---:|
| Sharpe Ratio | 1.21 |
| Max Drawdown | -12.3% |
| Hit Rate | 56.8% |
| Cumulative Return | 18.4% |
| Trades | 412 |

Interpretation (provisional):
- Ensemble appears strongest on classification metrics
- Backtest profile suggests moderate risk-adjusted performance
- Final claims require replacement with results from your finalized train/test period and robust out-of-sample validation

## Reproducibility and Runbook

Environment:
- Python 3.10+ (tested in local Python 3.12 environment)
- Install packages: `pip install -r requirements.txt`
- Install spaCy model: `python -m spacy download en_core_web_sm`
- Configure secrets via `.env` copied from `.env.example`

Execution order:
1. `python -m src.scraper`
2. `python -m src.preprocessor`
3. `python -m src.sentiment_models`
4. `python -m src.signal_generator`
5. `python -m src.backtester`
6. `streamlit run dashboard/app.py`

Testing:
- `python -m pytest -q`

## Key Limitations

- Placeholder metrics are still present in public-facing summary documents
- Strategy quality depends heavily on data quality and source regime shifts
- Potential risk of overfitting without strict temporal validation protocol
- Simplified assumptions on execution timing/slippage in current framework
- Some dependency installation paths can be problematic on Windows systems with long path limitations

## Recommended Next Improvements

Short-term:
- Replace all placeholder metrics with final experimental outputs
- Export and include confusion matrices, ROC curves, and equity curve plots in `reports/`
- Address warning cleanup in preprocessing and groupby operations

Medium-term:
- Add walk-forward model recalibration experiments as default reporting section
- Add benchmark strategies (buy-and-hold, random sign, momentum baseline)
- Track feature drift and sentiment regime changes over time

Long-term:
- Introduce realistic transaction cost/slippage models by ticker liquidity bucket
- Add intraday timestamps and event-time latency modeling
- Automate report generation with experiment metadata versioning

## Conclusion

The project demonstrates a complete and modular research pipeline for converting financial text into trading signals, with working core components and passing tests for critical logic paths. The architecture is well-positioned for portfolio presentation and iterative research. The next major step is to replace placeholder result tables with final, time-robust experimental evidence and benchmark comparisons.

