# ClaimsIQ Fix 35 — fresh evaluation of Fix 29B

Keep the 29B prompt fixed. This set has 15 easy, 15 medium and 20 hard questions. None repeats an earlier question verbatim. Similar concepts recur. The author knew previous errors and wrote both questions and SQL, so independent review is still useful. The difficulty mix differs from the earlier 30. Report counts by difficulty. Once inspected for tuning, this set becomes a regression set.

From the root with the existing environment and Fix 29 database:

    python fix35/run_fix35.py
    python fix35/run_fix35.py --gemini

Only the second command calls Gemini. Set GEMINI_API_KEY and GEMINI_MODEL first. Expect 50 questions plus possible retries. Rerun the same command to resume. Responses are under data/fix35, keyed by model, question set, schema and instructions. Keep the data and evaluator unchanged between attempts. Share only summary.json. Each question counts for two percentage points. Timings exclude backoff.

## Lessons from the three proposed upgrades

1. Stay-level SQL. The warehouse has 66,773 inpatient segments and 66,705 stays. Fix 29 supplied a precomputed table keyed by beneficiary and claim. All five targeted questions passed on the model run, although three earlier successes regressed. Fix 29B clarified when to filter raw segments by claim start date, when to use the stay timeline, and which columns to return. The remaining misses were 113, 129 and 130. Do not tune on this new set before reporting it.
2. Prediction serving. The tuned CatBoost ensemble scored 0.667743 pooled AUC against 0.668651 for the blend. Benchmark the tree pipeline first. Export preprocessing, feature order and model artifacts together. Test offline and online score parity, validate calibration separately and measure latency with and without SHAP. No live endpoint is included.
3. Access control. The SQL guard restricts statements and allowed tables. It does not establish user identity. Before exposing the service, add authenticated roles, restrict schema visibility and allowed relations by role, and enforce request budgets. Include denied-access tests for both raw claims and stay-level data. This experiment adds no authentication.

| Run | Correct | Hard | Median seconds | Prompt tokens |
|---|---:|---:|---:|---:|
| Fix 7 | 23/30 | 5/10 | 2.15 | 1953 |
| Fix 29 | 25/30 | 7/10 | 1.10 | 2227 |
| Fix 29B | 27/30 | 8/10 | 0.76 | 2317 |

Repeated testing makes these descriptive regression results. Single runs cannot isolate latency effects. The offline check executes reference SQL before and after SQLGlot validation. It cannot prove that each reference captures the intended business meaning.
