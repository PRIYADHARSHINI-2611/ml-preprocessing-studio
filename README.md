# ML Preprocessing Studio: An Intelligent, Explainable Dataset Preparation Platform

A full-stack machine learning data preparation platform built with **Python 3.10+, Flask, Pandas, NumPy, scikit-learn, SQLAlchemy (SQLite), ReportLab, joblib, Google Gemini API (with RAG), Bootstrap 5, Chart.js, and pytest**.

## Key Features

- **Phase 1 — Upload & Deep Profiling**: Drag-and-drop CSV upload (`.csv`, max 10 MB, multi-encoding UTF-8/Latin-1, `secure_filename`), optional target column & ML task selection (`classification`, `regression`, `none`), per-column stats (dtype, missingness, unique count, mean/median/std/min/max, skewness, IQR outlier count, top categories, numbers stored as text, ID-like, constant, high-cardinality), dataset diagnostics (duplicates, memory footprint, correlations `|r| > 0.90`, target class imbalance), and Chart.js visualizations.
- **Phase 2 — Explainable Recommendations & Leakage-Free Pipeline**: Rule-based recommender generating plain-English reasons and confidence ratings across missingness (`<5%`, `5–40%`, `>40%`), ID/constant removal, skew transforms (`log1p` / `Yeo-Johnson`), IQR outlier capping, encoding (Ordinal, One-Hot, Frequency, Target), scaling (`StandardScaler`, `RobustScaler`, `MinMaxScaler`), correlated column pruning, and imbalance advice. Users can accept, reject, or change every step before executing an 80/20 split-first `ColumnTransformer` (fit on training split only).
- **Phase 3 — Production Exports & SQLite History**: Download `cleaned_dataset.csv`, `preprocessing_report.pdf` (ReportLab), standalone `preprocessing_pipeline.py`, and fitted `preprocessing_pipeline.pkl` (`joblib`), plus persistent SQLite upload history with re-download and delete.
- **Phase 4 — RAG + Gemini Explainability**: Indexes `knowledge_base/*.md` preprocessing guides (using Gemini embeddings when configured, or TF-IDF cosine search offline), powers "Why this technique?", generates executive report summaries, and answers questions in the **"Ask about your dataset"** chat box with automatic rule-based fallback.
- **Phase 5 — Security & Automated Testing**: CSRF protection (`Flask-WTF`), defensive HTTP headers, `secure_filename`, size/type checks, automatic stale-file cleanup, and `pytest` coverage across edge cases.

## Local Setup & Running

```bash
cd ml-preprocessing-studio
python3 -m venv venv
source venv/bin/activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env            # Optional: add GEMINI_API_KEY and FLASK_SECRET_KEY
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Running Tests

```bash
cd ml-preprocessing-studio
pytest -v
```
