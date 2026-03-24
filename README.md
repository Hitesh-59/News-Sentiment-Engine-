# News Sentiment Trading Signal Engine

An end-to-end NLP + quant pipeline that transforms financial news flow into testable long/short trading signals.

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

## Prerequisites
- Python 3.10+
- NewsAPI + Reddit API keys

## Installation
1. `pip install -r requirements.txt`
2. `python -m spacy download en_core_web_sm`
3. Copy `.env.example` to `.env`

## Usage
- `python -m src.scraper`
- `python -m src.preprocessor`
- `python -m src.sentiment_models`
- `python -m src.signal_generator`
- `python -m src.backtester`
- `streamlit run dashboard/app.py`

## Project structure
| Path | Purpose |
|---|---|
| `src/` | Core pipeline modules |
| `notebooks/` | EDA/modelling/backtesting notebooks |
| `tests/` | Unit tests |
| `dashboard/` | Streamlit app |

## Model comparison results (placeholder)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| VADER | 0.58 | 0.55 | 0.56 | 0.61 |
| Logistic Regression | 0.64 | 0.60 | 0.62 | 0.68 |
| SVM | 0.63 | 0.61 | 0.62 | 0.67 |
| FinBERT | 0.69 | 0.66 | 0.67 | 0.74 |
| Ensemble | 0.72 | 0.69 | 0.70 | 0.78 |

## Backtest results (placeholder)
| Metric | Value |
|---|---:|
| Sharpe Ratio | 1.21 |
| Max Drawdown | -12.3% |
| Hit Rate | 56.8% |
| Cumulative Return | 18.4% |
| Trades | 412 |

## Limitations and future work
- Noisy headlines and social-media regimes can degrade performance.
- Add drift monitoring, intraday bars, and execution slippage models.

## License
MIT
