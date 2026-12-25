# Fix 30 — local readmission API

Extract from the ClaimsIQ root with the existing virtual environment. Stop other jobs using the warehouses. The exporter reads data/claims.duckdb, data/fix16_sample2/sample2.duckdb and data/fix17/sampleN/sampleN.duckdb for N=3 through 7. Install the repository dependencies and httpx if missing.

    python fix30/export.py
    python -m fix30.verify
    python -m uvicorn fix30.api:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/docs and select POST /predict-readmission. Use the exact JSON in the example.json path printed by verify. Both identifiers are strings. Existing analytics routes still query Sample 1. The new endpoint serves only eligible synthetic Sample 2 stays. No API key is needed for prediction. Keep this unauthenticated demo on localhost.

## Model and interpretation

One CPU CatBoost model uses the Fix 27 pooled trial 3 settings and seed 42. The original experiment averaged three seeds. This version fits preprocessing and trees on Sample 1 development beneficiaries and Samples 3–6. Sample 7 fits a logistic calibration map on raw margins and defines risk decile boundaries. Sample 7 participated in earlier tuning. Sample 2 has been repeatedly evaluated. These metrics are exploratory. Check Brier scores before and after calibration. Lower is better. The outcome uses the next admission within 0–30 days after discharge. Claims timing, calendar drift and incomplete observation limit interpretation. Synthetic demonstration only.

The exporter saves native CatBoost weights, preprocessing statistics, calibration and feature names, plus indexed transformed rows without outcome labels. Only trusted local artifacts should be loaded. Each export creates a version under data/fix30. Restart the server after exporting. Retain these artifacts locally. The active pointer changes after ten offline versus reloaded probability checks.

A decile of 10 means the highest risk band relative to Sample 7. SHAP contributions are signed changes in calibrated log odds. Positive increases the score, negative decreases it. Only the three largest absolute contributions are shown. They are model explanations, not causes. Time features can appear.

Verification measures 100 sequential warm requests through FastAPI TestClient. Lookup measures the database query. Total scoring includes lookup, locking, inference and SHAP. In-process HTTP includes framework overhead and excludes network latency. Deployment latency and concurrency remain untested.
