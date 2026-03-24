# Reports folder

| File | Purpose |
|------|---------|
| **`Project_Final_Report.md`** | Polished final report template (TOC, tables, placeholders). **Use this as the canonical Markdown report** if `final_report.md` is locked or outdated. |
| **`final_report.md`** | Legacy / working copy — if it still shows older text, close it in your editor and copy `Project_Final_Report.md` over it, or merge manually. |
| **`Final_Report.docx`** | Word version: narrative, methodology, achievements, placeholder results tables. Regenerate with the script below. |
| **`generate_final_report_docx.py`** | Builds `Final_Report.docx` (requires `python-docx`). |
| **`backtest_results.csv`** | Export target for backtest rows (populate after runs). |

## Regenerate the Word document

```powershell
cd c:\Users\hites\news_sentiment_project\news_sentiment_engine
python -m pip install python-docx
python reports\generate_final_report_docx.py
```

Edit **`Project_Final_Report.md`** and/or **`generate_final_report_docx.py`** when you have final metrics, then regenerate the `.docx`.
