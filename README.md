# ClaimsIQ

Healthcare claims analytics backend on CMS DE-SynPUF Sample 1 (synthetic
Medicare claims, 2008-2010): a typed DuckDB warehouse, an analytics API, a
guarded natural-language-to-SQL endpoint, and a 30-day readmission model.

## Architecture

1. `scripts/build_db.py` downloads the 8 Sample 1 files on parallel threads (I/O-bound) and loads typed tables into `data/claims.duckdb` with DuckDB's parallel CSV reader, swapped in atomically.
2. `app/db.py` opens DuckDB read-only with file and network access disabled and settings locked; each query gets its own cursor and is interrupted after 10 s.
3. `app/main.py` (FastAPI): three sync analytics `GET` endpoints run in the threadpool with bound parameters.
4. `POST /query` is async: `app/nl2sql.py` builds the prompt from the live schema and calls Gemini (`gemini-3.5-flash`, free tier) through the async `google-genai` SDK.
5. `app/guard.py` (sqlglot) is the security boundary: one SELECT, allowlisted tables, no table or file functions, `LIMIT` capped at 1000, length cap. It returns SQL regenerated from the tree it checked.
6. A guard or DuckDB error goes back to the model once; after that the API answers 400 (guard), 422 (database) or 504 (timeout).
7. `scripts/eval_sql.py` scores 50 gold questions; `scripts/eval_adversarial.py` runs 20 attacks against the guard and against `/query`.
8. `scripts/train_readmission.py` builds the label and features in SQL and trains XGBoost with a split by beneficiary.
9. Every number lands in `results.json`; `scripts/make_readme.py` writes the table below from it.
10. GitHub Actions runs `pytest` against a small fixture database built by the real loader.

## Run (Windows Command Prompt, from the project folder)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -e ".[dev]"
    python -m pytest
    python scripts\build_db.py
    python scripts\train_readmission.py
    set /p GEMINI_API_KEY=<api.txt
    python scripts\eval_sql.py
    python scripts\eval_adversarial.py
    python scripts\make_readme.py
    uvicorn app.main:app

`pytest` needs no data or key. `build_db.py` downloads and loads the data
(downloads are cached). `api.txt` holds only the Gemini key; it is
git-ignored. Without a key, `eval_sql.py` stops and `eval_adversarial.py`
runs only the guard half. The API serves docs at http://127.0.0.1:8000/docs.
On macOS/Linux: `source .venv/bin/activate`, forward slashes,
`export GEMINI_API_KEY=...`.

Endpoints: `GET /cost-by-year`, `GET /top-diagnoses`,
`GET /utilization-by-age-band`, `POST /query {"question": "..."}`.

## Results

Generated from `results.json`; per-question logs are in `eval/`.

<!-- results:start -->
| Stage | Metric | Value |
|---|---|---|
| 1 Data | rows: `beneficiary_summary` | 343,644 |
| 1 Data | rows: `inpatient_claims` | 66,773 |
| 1 Data | rows: `outpatient_claims` | 790,790 |
| 1 Data | rows: `carrier_claims` | 4,741,335 |
| 1 Data | rows: `prescription_drug_events` | 5,552,421 |
| 1 Data | rows: `total` | 11,494,963 |
| 5 NL-to-SQL | execution accuracy, 50 questions (gemini-3.5-flash-lite) | 92.0% |
| 5 NL-to-SQL | accuracy easy / medium / hard | 100.0% / 100.0% / 71.4% |
| 5 NL-to-SQL | latency p50 / p95 | 2.3 s / 4.06 s |
| 5 NL-to-SQL | average tokens per question, prompt / output | 1,958 / 84 |
| 5 NL-to-SQL | average cost per question at paid-tier prices (free tier: 0) | not run |
| 5 Adversarial | blocked by `guard.validate`, raw SQL (20 attacks) | 100.0% |
| 5 Adversarial | blocked through `POST /query` | 100.0% |
| 5 Adversarial | database unchanged after attacks | yes |
| 6 Readmission | test AUC, held-out beneficiaries | 0.5464 |
| 6 Readmission | 30-day readmission rate train / test | 6.31% / 7.22% |
| 6 Readmission | stays train / test | 30,744 / 7,743 |
<!-- results:end -->

## Limitations

- **Synthetic data.** CMS made DE-SynPUF for building software, not for drawing conclusions about patients; every result here is an engineering result, not a clinical finding.
- **Small eval set.** 50 questions, one model (Gemini free tier, so rate limits pace the run), one run: each question moves accuracy by 2 points. Correctness is judged by equal result sets (2-decimal rounding, any column order), so a wrong query can match by coincidence and a reasonable alternative reading can be marked wrong.
- **Single model, no tuning.** XGBoost runs with library defaults. The label counts any admission 0-30 days after discharge (transfers included) and ignores deaths; 2008 stays are excluded because chronic-condition flags come from the previous year.
- **Guard design.** Table checks are an allowlist; function checks are a denylist, backed by DuckDB's read-only mode, disabled external access and locked settings.
- **Not production-hardened.** No authentication or rate limiting on `/query`. `POST /predict-risk` was not built: it would not fit the 30-line budget.
- **Source quirk.** CMS's Sample 1 page links its 2010 beneficiary file under a Sample 20 name; the loader refuses the build if any 2009/2010 beneficiary is missing from 2008.
