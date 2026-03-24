"""Generate reports/Final_Report.docx from project narrative (no external template).

Run from repo root:
  python reports/generate_final_report_docx.py

Requires: pip install python-docx
"""

from __future__ import annotations

from pathlib import Path

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt
except ImportError as e:
    raise SystemExit(
        "Missing python-docx. Install with: python -m pip install python-docx"
    ) from e


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str, bold: bool = False) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(11)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
    for r, row in enumerate(rows):
        cells = table.rows[r + 1].cells
        for c, val in enumerate(row):
            cells[c].text = val


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "Final_Report.docx"

    doc = Document()
    title = doc.add_heading("Final Report", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st = doc.add_paragraph()
    st.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = st.add_run("News Sentiment Trading Signal Engine")
    r.bold = True
    r.font.size = Pt(14)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run("Author: [Your Name]  |  Date: [Month Year]  |  Repo: [GitHub URL]\n")
    meta.add_run("Python 3.10+  |  Unit tests: 13 passed (pytest)")

    doc.add_paragraph()

    add_heading(doc, "1. Executive Summary", 1)
    add_para(
        doc,
        "This project delivers an end-to-end NLP and quantitative pipeline that turns financial "
        "news and social text into testable long/short/hold trading signals. Data flows from APIs "
        "into SQLite, through preprocessing and multi-model sentiment scoring, into signal rules "
        "and backtesting, with an optional Streamlit dashboard for exploration.",
    )

    add_heading(doc, "2. Problem & Objectives", 1)
    add_bullets(
        doc,
        [
            "Operationalize noisy text (headlines, summaries, social posts) into structured sentiment per ticker and time.",
            "Compare lexicon (VADER), classical ML (Logistic Regression / SVM), and transformer (FinBERT) approaches plus an ensemble.",
            "Generate signals using rolling z-scores and a news-volume filter to reduce low-conviction days.",
            "Measure outcomes with forward returns, transaction costs, Sharpe ratio, drawdown, and related metrics.",
        ],
    )

    add_heading(doc, "3. What We Implemented", 1)
    add_table(
        doc,
        ["Component", "Path", "Purpose"],
        [
            ["Ingestion", "src/scraper.py", "NewsAPI, Yahoo Finance, Reddit → database"],
            ["Storage", "src/database.py", "SQLite persistence"],
            ["Preprocessing", "src/preprocessor.py", "Clean text, spaCy, deduplication"],
            ["Features", "src/feature_engineering.py", "ML feature preparation"],
            ["Sentiment", "src/sentiment_models.py", "VADER, ML, FinBERT"],
            ["Ensemble", "src/ensemble.py", "Combined ensemble_score"],
            ["Signals", "src/signal_generator.py", "Daily agg, z-score, volume filter"],
            ["Backtest", "src/backtester.py", "Returns, costs, metrics, permutation test"],
            ["Dashboard", "dashboard/app.py", "Streamlit UI"],
            ["Research", "notebooks/", "EDA, modelling, backtesting notebooks"],
            ["Tests", "tests/", "Automated validation of core logic"],
        ],
    )
    doc.add_paragraph()

    add_heading(doc, "4. Methodology (Summary)", 1)
    add_heading(doc, "4.1 Preprocessing", 2)
    add_bullets(
        doc,
        [
            "Remove HTML, URLs, and emails; normalize case and whitespace.",
            "Tokenize and lemmatize with spaCy (en_core_web_sm); remove stopwords (NLTK).",
            "Flag near-duplicate headlines via TF-IDF cosine similarity.",
        ],
    )
    add_heading(doc, "4.2 Sentiment & signals", 2)
    add_bullets(
        doc,
        [
            "Score articles with VADER, trained ML models, and FinBERT; combine in an ensemble where configured.",
            "Aggregate to daily ticker sentiment; compute rolling z-scores (configurable lookback).",
            "Apply rolling median news-volume filter; emit LONG / SHORT / HOLD relative to z_threshold.",
        ],
    )
    add_heading(doc, "4.3 Backtesting", 2)
    add_bullets(
        doc,
        [
            "Merge signals with yfinance prices; compute 1-day and 3-day forward returns.",
            "Adjust for transaction costs; report Sharpe, max drawdown, hit rate, cumulative return, trade count.",
            "Optional permutation-style assessment of Sharpe (see Backtester.run_permutation_test).",
        ],
    )

    add_heading(doc, "5. Results", 1)
    add_para(
        doc,
        "The tables below match the repository README placeholders. Replace every numeric cell with "
        "outputs from your completed notebook runs and backtests before submission or publication.",
        bold=False,
    )

    add_heading(doc, "5.1 Model comparison (replace with your runs)", 2)
    add_table(
        doc,
        ["Model", "Precision", "Recall", "F1", "ROC-AUC"],
        [
            ["VADER", "0.58", "0.55", "0.56", "0.61"],
            ["Logistic Regression", "0.64", "0.60", "0.62", "0.68"],
            ["SVM", "0.63", "0.61", "0.62", "0.67"],
            ["FinBERT", "0.69", "0.66", "0.67", "0.74"],
            ["Ensemble", "0.72", "0.69", "0.70", "0.78"],
        ],
    )
    doc.add_paragraph()

    add_heading(doc, "5.2 Backtest summary (replace with your runs)", 2)
    add_table(
        doc,
        ["Metric", "Value"],
        [
            ["Sharpe Ratio", "1.21"],
            ["Max Drawdown", "-12.3%"],
            ["Hit Rate", "56.8%"],
            ["Cumulative Return", "18.4%"],
            ["Trades", "412"],
        ],
    )
    doc.add_paragraph()

    add_heading(doc, "6. What We Achieved", 1)
    add_bullets(
        doc,
        [
            "A modular pipeline from data ingestion through backtesting and dashboard visualization.",
            "Multiple sentiment methodologies in one codebase for fair comparison.",
            "Automated tests (13 passed) validating preprocessing, signal rules, and backtester mechanics.",
            "Clear runbook (README) and configuration pattern (.env from .env.example).",
        ],
    )

    add_heading(doc, "7. Validation & Quality", 1)
    add_bullets(
        doc,
        [
            "pytest: 13 tests passing for preprocessor, signal_generator, and backtester.",
            "Known minor warnings: BeautifulSoup locator warning on some inputs; pandas groupby.apply deprecation in signal_generator — safe to address in a maintenance pass.",
        ],
    )

    add_heading(doc, "8. Limitations & Future Work", 1)
    add_bullets(
        doc,
        [
            "Placeholder metrics must be replaced with time-safe, out-of-sample experiments.",
            "Execution assumptions (slippage, shorts, liquidity) are simplified.",
            "Regime shifts and source quality can dominate model performance.",
            "On Windows, very long package paths may complicate full requirements.txt installs; consider venv + long path support.",
            "Future: benchmark strategies, CI, drift monitoring, richer execution model.",
        ],
    )

    add_heading(doc, "9. Reproducibility", 1)
    add_para(
        doc,
        "Install dependencies, download spaCy model, configure .env, then run pipeline modules in order; "
        "launch dashboard with streamlit; run tests with pytest. See README.md for exact commands.",
    )

    add_heading(doc, "10. Conclusion", 1)
    add_para(
        doc,
        "The project successfully implements a research-grade architecture for news-driven sentiment "
        "signals with test-backed core logic. Strengthening the final narrative requires substituting "
        "placeholder result tables with empirical results, plots (equity curve, ROC, confusion matrices), "
        "and explicit discussion of robustness and limitations.",
    )

    doc.save(out_path)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
