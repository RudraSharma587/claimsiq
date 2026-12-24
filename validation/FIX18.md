# Fix 18 · Does the timing of claims improve ranking?

The primary comparison adds all 23 temporal inputs to the 51 Fix 17 inputs. Eight separate fits add one family at a time. A sensitivity check repeats the comparison with four inherited timing-sensitive features removed.

We fit on 222,516 stays from Sample 1 development beneficiaries and Samples 3–7. Every fit uses the same 38,501 Sample 2 stays, model settings, training-only imputation and scaling as [Fix 17](FIX17.md). Sample 2 has been used repeatedly for development. Sample 8 remains reserved. All records are synthetic.

## Feature definitions

For each admission, look back 365 days, excluding admission day. Use outpatient and carrier claim end dates, requiring valid start and end dates. Use service dates for prescriptions. Claims are counted as rows. These dates do not establish when payment information became available in a live system.

| Family | Inputs | Definition |
|---|---:|---|
| Acceleration | 3 | Count in days 1–30 minus count in days 31–60, per stream |
| Spending | 3 | Same difference for claim payments or prescription costs |
| Decay | 6 | Sum of event weights with 14- and 60-day half-lives |
| Intervals | 2 | Mean and sample standard deviation of days between consecutive prior admissions |
| Products | 2 | Distinct prescription product codes over 30 and 365 days |
| Providers | 2 | Distinct first-line performing physician IDs on carrier claims over 30 and 365 days |
| Readmissions | 2 | Count and fraction of consecutive prior stay pairs with a 0–30 day discharge-to-admission gap |
| Relative | 3 | (30-day count + 1) divided by (count in days 31–365 × 30/335 + 1) |

For intervals and readmissions, both prior stays must start within the window and finish before the index admission. Undefined intervals and fractions stay missing for the fitted imputer. Provider counts are a proxy because only the first line is used.

The reduced models drop historical inpatient, outpatient and carrier payment totals and days since last discharge. The original payment windows can include claims ending after admission, and overlapping stays can yield a negative discharge gap. This sensitivity analysis does not verify real-world feature availability or change the inherited outcome label.

## Reproduce

After [building the Fix 17 databases](FIX17.md), run from the repository root.

```sh
python -m pytest -q
python validation/run_fix18.py
```

The runner writes aggregate checkpoints to `data/fix18/results.json`. The [published run](../benchmarks/fix18.json) includes settings, input names, decile summaries and dependency versions. Training used cached feature matrices from the same extraction code. No patient-level records or fitted estimators are included.

## Results

Intervals are the 2.5th and 97.5th percentiles of 500 paired beneficiary bootstrap AUC differences. The reduced combined model uses the reduced baseline as its reference. All other comparisons use Fix 17. Intervals reflect evaluation sampling conditional on fitted models. Individual family comparisons are exploratory, with no adjustment for multiple testing. Hits count positive labels in the highest-scored 3,850 stays.

| Model | ROC-AUC | AUC change (95% interval) | AP | Lift | Hits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.65791 | Reference | 0.11991 | 2.313× | 599 | 0.061424 |
| combined | 0.65711 | -0.00080 (-0.00225, +0.00067) | 0.12080 | 2.309× | 598 | 0.061425 |
| acceleration | 0.65722 | -0.00069 (-0.00184, +0.00043) | 0.12006 | 2.251× | 583 | 0.061430 |
| spending | 0.65730 | -0.00061 (-0.00173, +0.00063) | 0.12023 | 2.286× | 592 | 0.061424 |
| decay | 0.65809 | +0.00018 (-0.00116, +0.00136) | 0.12054 | 2.278× | 590 | 0.061416 |
| intervals | 0.65696 | -0.00095 (-0.00206, +0.00028) | 0.12024 | 2.290× | 593 | 0.061425 |
| products | 0.65669 | -0.00122 (-0.00218, -0.00015) | 0.11905 | 2.270× | 588 | 0.061450 |
| providers | 0.65703 | -0.00088 (-0.00193, +0.00018) | 0.11913 | 2.236× | 579 | 0.061446 |
| readmissions | 0.65626 | -0.00164 (-0.00270, -0.00058) | 0.12018 | 2.301× | 596 | 0.061436 |
| relative | 0.65730 | -0.00061 (-0.00171, +0.00060) | 0.11963 | 2.290× | 593 | 0.061435 |
| reduced base | 0.65478 | Reference | 0.11969 | 2.321× | 601 | 0.061456 |
| reduced combined | 0.65572 | +0.00094 (-0.00027, +0.00216) | 0.11972 | 2.297× | 595 | 0.061444 |

## Decision

Keep Fix 17 as the comparison baseline. Adding all 23 features improved average precision slightly but captured 598 positives against 599. Only time decay improved the baseline AUC among individual families, by 0.00018, with an interval spanning zero and nine fewer positives in the top decile. No feature family improved both AUC and top-decile lift. The reduced baseline captured 601 positives. Its lower AUC illustrates why the ranking objective matters.
