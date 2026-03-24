# News Sentiment Trading Signal Engine

Turn financial news and social text into testable **LONG/SHORT/HOLD** trading signals using NLP, then evaluate performance with backtesting metrics.

## Why this project matters
- Financial text is noisy and unstructured; this project converts it into structured, tradable signals.
- It combines lexicon, classical ML, and transformer-based sentiment models in one reproducible pipeline.
- It includes automated tests and a dashboard for practical demonstration.

## Final Report (Pinned)
- Full project write-up: [`reports/Project_Final_Report.md`](reports/Project_Final_Report.md)
- Word report version: `reports/Final_Report.docx`

## Architecture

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
[SQLite/report CSV] -> [Streamlit dashboard]
```

## Tech Stack
- Python, pandas, NumPy, scikit-learn
- spaCy, NLTK, VADER, transformers (FinBERT)
- SQLite, Streamlit, pytest

## How to run (Interview/Recruiter quick start)

### 1) Setup
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Copy `.env.example` to `.env` and fill required keys:
- `NEWS_API_KEY`
- `REDDIT_CLIENT_ID`
- `REDDIT_CLIENT_SECRET`
- `REDDIT_USER_AGENT`

### 2) Run the pipeline
```bash
python -m src.scraper
python -m src.preprocessor
python -m src.sentiment_models
python -m src.signal_generator
python -m src.backtester
```

### 3) Launch dashboard
```bash
streamlit run dashboard/app.py
```

### 4) Run tests
```bash
python -m pytest -q
```

## Project structure
| Path | Purpose |
|---|---|
| `src/` | Core data, NLP, signal, and backtest modules |
| `tests/` | Unit tests for preprocessor, signal logic, and backtester |
| `dashboard/` | Streamlit app for exploration and metrics |
| `notebooks/` | EDA, modelling, and backtesting notebooks |
| `reports/` | Final report, docx, and result artifacts |

## Current results (placeholders in repo)

### Model comparison
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| VADER | 0.58 | 0.55 | 0.56 | 0.61 |
| Logistic Regression | 0.64 | 0.60 | 0.62 | 0.68 |
| SVM | 0.63 | 0.61 | 0.62 | 0.67 |
| FinBERT | 0.69 | 0.66 | 0.67 | 0.74 |
| Ensemble | 0.72 | 0.69 | 0.70 | 0.78 |

### Backtest summary
| Metric | Value |
|---|---:|
| Sharpe Ratio | 1.21 |
| Max Drawdown | -12.3% |
| Hit Rate | 56.8% |
| Cumulative Return | 18.4% |
| Trades | 412 |

## Known limitations
- Current published metrics are placeholders and should be replaced by final experiment outputs.
- Performance can vary with market regime shifts and news quality.
- Execution assumptions (slippage/liquidity) are simplified.

## License
MIT
