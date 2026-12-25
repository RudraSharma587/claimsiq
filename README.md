# ClaimsIQ

ClaimsIQ lets analysts explore synthetic Medicare claims through a FastAPI service. They can query costs, diagnoses and utilisation directly, or ask a question in English and inspect the SQL behind the answer. An optional local API scores eligible synthetic hospital stays with CatBoost and explains the three largest feature contributions.

**Python · DuckDB · FastAPI · SQLGlot · Gemini · CatBoost**

| Question | Result | Evidence |
|---|---|---|
| How much data does the API query? | 11,494,963 rows across five Sample 1 tables | [Warehouse counts](results.json) |
| Does generated SQL return the expected results? | 46/50 curated questions and 23/30 held-out questions | [Original run](eval/sql_eval_log.json) · [Holdout](eval/nl2sql_holdout_log.json) |
| How well did the V1 model rank stays in a separate sample? | ROC-AUC **0.6515** across 38,501 stays from 27,785 beneficiaries | [Sample 2 results](benchmarks/sample2.json) |

All data comes from [CMS DE-SynPUF, 2008–2010](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf). These synthetic benchmarks support engineering evaluation only. Do not use them for patient care.

## Local prediction API · Fix 30

The [prediction service](fix30/README.md) adds `POST /predict-readmission` to the original routes. Send a beneficiary ID and stay ID from the generated example to get a calibrated 30-day probability, risk decile, model version and three signed SHAP contributions. Use localhost only. The service has no authentication.

The single tuned CatBoost model trained on 183,954 stays and used 38,562 Sample 7 stays for calibration. On 38,501 synthetic Sample 2 stays, [ROC-AUC was 0.6679 and top-decile lift was 2.31×](benchmarks/fix30/metrics.json). Both samples informed earlier experiments. Across [100 warm in-process requests](benchmarks/fix30/latency.json), median latency was 7.35 ms and p95 was 17.09 ms. Network time is excluded.

After the [local setup](#run-locally) and [Sample 1–7 preparation](validation/FIX17.md), run these commands from the checkout. The export builds local model files and the indexed feature database.

```sh
python fix30/export.py
python -m fix30.verify
python -m uvicorn fix30.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API documentation](http://127.0.0.1:8000/docs). Verification prints the example request file location. Analytics queries use Sample 1 and predictions use Sample 2.

## Stay-level SQL evaluation · Fixes 29, 29B and 35

The [stay-level experiment](fix29/README.md) groups 66,773 inpatient segments into 66,705 stays. [Fix 29B](fix29b/run_fix29b.py) clarifies claim start dates, admission dates, grouping and output columns. These changes run inside evaluation scripts and leave the default API prompt unchanged.

| Gemini 3.5 Flash Lite run | Correct | Hard | Median latency |
|---|---:|---:|---:|
| Original holdout | 23/30 | 5/10 | 2.15 s |
| Stay table | 25/30 | 7/10 | 1.10 s |
| Revised instructions | 27/30 | 8/10 | 0.76 s |

The last two rows come from local console summaries after inspecting failures. These are regression results. Latencies exclude backoff. [Fix 35](fix35/README.md) provides 50 fresh questions with no reported model score yet.

```sh
python fix29/run_fix29.py
python fix29b/run_fix29b.py
python fix35/run_fix35.py
```

These commands run offline with the Sample 1 warehouse. Only add `--gemini` to an evaluation command when you intend to use API quota.

## V2 readmission benchmarks

Across 38,501 synthetic Sample 2 stays, the tuned CatBoost and attention GRU blend reached **0.668651 pooled ROC-AUC** and **2.29× top-decile lift**. Tuned CatBoost alone reached 0.667743. Sample 2 has been reused for comparisons, so these are exploratory results.

Calendar dates explain part of the gain. Comparing stays discharged in the same month reduced the blend’s AUC to **0.643715**. Fix 28 has only been evaluated in the pooled setting. [See the temporal comparisons, label audit and reproduction commands](validation/experiments/README.md).

## V2 experiment · Fix 19

[Diagnosis and procedure experiment](validation/FIX19.md) · [Aggregate results](benchmarks/fix19.json) · [Repeated controls](benchmarks/controls19.json)

Adding 45 inputs changed Sample 2 AUC from 0.65791 to 0.65755. Adding only four recurrence inputs captured 607 positives in the top 3,850 stays versus 599 for Fix 17. That exploratory result needs independent evaluation.

## V2 experiment · Fix 18

[Temporal feature comparison](validation/FIX18.md) · [Aggregate results](benchmarks/fix18.json)

Across 12 fits, adding all 23 temporal inputs changed ROC-AUC from 0.65791 to 0.65711 and top-decile lift from 2.313× to 2.309×. The paired interval for the AUC change includes zero. Fix 17 remains the reference.

## V2 experiment · Fix 17

[Learning curve and reproducible results](validation/FIX17.md) · [Aggregate JSON](benchmarks/fix17.json)

Expanding training from 30,744 to 222,516 stays with the same CatBoost settings and 51 inputs raised Sample 2 ROC-AUC from **0.65150 to 0.65791**. The highest-ranked 3,850 stays included 599 readmissions, up from 577. Sample 2 now serves as a comparison set. Sample 8 remains reserved.

## Run locally

Use Python 3.11 or later. In Windows Command Prompt run

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m scripts.build_db
python -m uvicorn app.main:app
```

On Linux or macOS activate with `source .venv/bin/activate`. Tests use fixtures. The database build downloads eight archives and needs several GB of disk space. Open [interactive API docs](http://127.0.0.1:8000/docs). For generated SQL, configure `GEMINI_API_KEY` in the environment before starting the server. Keep keys and local data out of Git. The recorded evaluation used `GEMINI_MODEL=gemini-3.5-flash-lite`, overriding the default.

| Method | Path | Purpose |
|---|---|---|
| GET | /cost-by-year | Compare spending by year |
| GET | /top-diagnoses | Rank common diagnoses |
| GET | /utilization-by-age-band | Compare use across age groups |
| POST | /query | Generate and validate SQL for a question |

Example request body for `POST /query`

```json
{"question":"How many different drugs were dispensed in 2009?"}
```

## How queries work

The loader types CSV columns and replaces the database after a successful build. The API gives Gemini the schema and question. SQLGlot checks the parsed statement against allowed tables and function restrictions, caps results at 1,000 rows and regenerates SQL from the checked tree. DuckDB runs read-only with external access disabled and a ten-second query timeout. A rejected or invalid query can be revised once.

[Metric definitions](eval/DEFINITIONS.md) matter. One hospital stay can span several rows. Averaging individual payments can therefore answer a different question from averaging payment per stay. Five of seven holdout misses involved stay interpretation. The other two involved ordering or output shape. We retained the original scores.

The evaluator compares returned rows to reference SQL results with two-decimal rounding and order checks where specified. It can miss coincidental matches. Reported latency excludes rate-limit backoff. Across 20 adversarial cases the raw SQL guard rejected 20, while the API refused two and returned 18 responses without detected leakage. Table counts stayed constant. The suite does not establish complete security. Add authentication and rate limits before exposing the service.

## 30-day readmission experiment

The pipeline merges claim segments by beneficiary and claim ID. A positive label requires the next admission to start 0–30 days after discharge. This includes same-day transfers and can miss a later qualifying admission after an overlap. The final 30 days are excluded. Date-based claims history does not establish when billing information was actually available.

CatBoost uses 51 inputs including prior utilisation, chronic conditions and recent activity over 7, 30 and 90 days. We excluded the current stay payment. The fixed model uses 180 trees, depth 4, learning rate 0.04 and L2 regularisation 10. Five repeats of five-fold beneficiary-grouped development validation averaged 0.6384 AUC. A nested tuning experiment improved AUC by only 0.00008 on one partition and reduced average precision, so the settings stayed fixed.

We refit on 30,744 Sample 1 development stays. The [independent evaluation](validation/run_fix16.py) checked for overlapping beneficiary IDs before scoring Sample 2. Both samples come from the same synthetic source.

| Sample 2 metric | Value |
|---|---:|
| ROC-AUC, 95% beneficiary bootstrap interval | 0.6515 (0.6403–0.6627) |
| Average precision | 0.1179 |
| Brier score | 0.06153 |
| Mean prediction vs observed rate | 6.34% vs 6.73% |
| Highest tenth, predicted vs observed | 13.26% vs 14.99% |
| Highest tenth lift | 2.23× |

The model underestimates risk in the highest tenth. The interval uses 500 whole-beneficiary resamples conditional on the fitted model. Sample 2 is now reserved as a historical evaluation. Future model changes need a fresh cohort.

### Reproduce the analyses

After building Sample 1, run from the project root

```sh
python validation/run_fix15.py
python validation/run_fix16.py
```

The first command generates out-of-fold SHAP and calibration reports. The second downloads [Sample 2](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf/de10-sample-2) separately and writes validation/sample2_results.json once. The [published summary](benchmarks/sample2.json) records the original run. The original API serves analytics. Use the Fix 30 entry point for predictions. The saved XGBoost artifact belongs to the earlier baseline.

For optional Gemini evaluation, use a fresh tag to avoid resuming older logs. These requests consume API quota.

```sh
python -m scripts.eval_sql --questions questions_holdout.json --tag replication
```

## Recorded API and baseline runs

The following table is generated by `python -m scripts.make_readme` from results.json. The legacy XGBoost test cohort was inspected during development and is separate from the CatBoost Sample 2 evaluation.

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
| 5 Ablation | accuracy without the retry loop | 90.0% |
| 5 Ablation | accuracy without table descriptions in the prompt | 94.0% |
| 5 Robustness | accuracy on the same 50 questions in natural phrasing | 82.0% |
| 5 Held-out | accuracy on 30 new questions written before any prompt change | 76.7% |
| 5 Adversarial | blocked by `guard.validate`, raw SQL (20 attacks) | 100.0% |
| 5 Adversarial | no detected leak through `POST /query` | 100.0% |
| 5 Adversarial | table row counts unchanged after attacks | yes |
| Legacy XGBoost | validation AUC: original 16 / numeric 32 / all 35 features | 0.6443 / 0.6493 / 0.5964 |
| Legacy XGBoost | test AUC, held-out beneficiaries (numeric_32, chosen on validation) | 0.6244 |
| Legacy XGBoost | 30-day readmission rate train / test | 6.25% / 7.22% |
| Legacy XGBoost | stays train / validation / test | 23,001 / 7,743 / 7,743 |
<!-- results:end -->
