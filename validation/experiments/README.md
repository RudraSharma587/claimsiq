# Readmission experiments 20–28

These offline experiments use synthetic CMS claims. Sample 1 development beneficiaries and Samples 3–7 supply 222,516 eligible training stays for the pooled comparison. Sample 2 contains 38,501 stays, 27,785 beneficiaries and 2,590 positive labels. The original outcome checks the next admission within 0–30 days. We repeatedly inspected Sample 2, so these results are exploratory. Sample 8 remains reserved.

## What changed

- **20–22** Compared CatBoost with recurrent models using claims histories. An equal CatBoost and hybrid GRU blend reached 0.659862 AUC. A weighted ensemble reached 0.661181. The attention experiment reached 0.661014.
- **23** Checking every admission in the 30-day window recovered 43 additional positives after overlapping stays. We kept the original definition for model comparisons. [Label audit](../../benchmarks/fix23.json)
- **24–25** Inpatient starts fell from 1,821 in January 2010 to 238 in December. Among beneficiaries in the stable coverage group, starts also fell from 1,111 to 121. These counts cannot establish the cause. Calendar alone reached 0.58772 pooled AUC and 0.5 within months. Adding calendar inputs to CatBoost raised pooled AUC from 0.657908 to 0.666809 but within-month AUC only from 0.640479 to 0.641310.
- **26–27** Compared neural blends with Optuna-tuned CatBoost across time windows. [Search results](../../benchmarks/fix27.json)
- **28** Replaced the tree component using Fix 27 settings. Sample 7 supplied blend selection data and had participated in tree tuning. The selected combined blend used 80% tuned CatBoost and 20% attention GRU. Only the pooled run was reported.

## Temporal comparisons

| Evaluation | Training ends | Fix 26 combined blend AUC | Fix 27 tuned tree ensemble AUC |
|---|---|---:|---:|
| Pooled | Both years | 0.668085 | 0.667743 |
| Jan–Nov 2010 | Nov 2009 | 0.648129 | 0.646162 |
| Jul–Nov 2010 | May 2010 | 0.656641 | 0.665306 |

## Fix 28 pooled comparison

The table transcribes the local run's rounded console results. Within-month AUC weights each month's AUC by its number of positive-negative pairs. Lift compares the highest-scoring tenth with the full sample. AP is average precision.

| Inputs and model | AUC | Within-month AUC | AP | Lift |
|---|---:|---:|---:|---:|
| Static tuned blend | 0.660315 | 0.640896 | 0.119639 | 2.3205 |
| Calendar + static, Fix 26 reference | 0.668085 | 0.643175 | 0.121742 | 2.2896 |
| Tuned CatBoost | 0.667743 | 0.642617 | 0.123300 | 2.2510 |
| Replace tree, keep weights | 0.668302 | 0.643480 | 0.122173 | 2.3051 |
| Retune blend weights | 0.668651 | 0.643715 | 0.123309 | 2.2896 |
| Logistic stack | 0.668187 | 0.643319 | 0.122430 | 2.2665 |
| Mean percentile rank | 0.668467 | 0.643748 | 0.121962 | 2.3302 |

All rows after the static comparison include calendar features. Rank averaging depends on the scoring batch and has no probability interpretation. The small differences need fresh evaluation before model selection. These runs do not establish clinical performance or online feature availability.

## Reproduce locally

From the repository root, install the optional dependencies. Follow [Fix 17](../FIX17.md) through Sample 7 if the databases are missing. The following command uses the recorded search settings and permits local CPU training on a cache miss. It needs no Gemini key.

```sh
python -m pip install -e ".[experiments]"
python validation/experiments/run_fix28.py --summary benchmarks/fix27.json --pooled-only --rebuild-neural
```

To repeat the preceding experiments, run the following commands. Omit --pooled-only on Fix 28 to run the additional temporal windows. To use a new search, pass the resulting full data/fix27/summary_*.json filename to --summary.

```sh
python validation/experiments/run_fix20.py --full
python validation/experiments/run_fix21.py --full --cpu
python validation/experiments/run_fix22.py --full --cpu
python validation/experiments/run_fix23.py
python validation/experiments/run_fix24.py
python validation/experiments/run_fix25.py --full
python validation/experiments/run_fix26.py --cpu
python validation/experiments/run_fix27.py --trials 10
```

Fix 23 uses Fix 21 predictions for its model comparisons. Shared scripts now live together, so source fingerprints differ from the standalone downloads. Expect a fresh cache on first use. Keep databases and prediction caches local. The FastAPI service does not load these models.
