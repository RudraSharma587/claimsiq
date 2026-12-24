# Fix 19 · Do diagnosis and procedure codes improve readmission ranking?

The primary experiment compares the 51-input Fix 17 CatBoost model with a 96-input version. Both use 222,516 training stays from Sample 1 development beneficiaries and Samples 3–7. Each fit uses identical hyperparameters and training-only preprocessing. The comparison set is Sample 2, with 38,501 stays from 27,785 beneficiaries and 2,590 positive labels. Sample 2 has been reused in development. Sample 8 remains reserved.

## What the 45 new inputs measure

| Family | Count | Definition |
|---|---:|---|
| Diagnoses | 20 | Presence of each of 20 fixed ICD-9 prefixes during the preceding year |
| Burden | 4 | Numbers of prefixes on at least one, two and three distinct dates, plus the maximum dates for a single prefix |
| Change | 4 | Prefixes seen only in the last 30 days, seen both recently and earlier, absent recently, or on more dates in days 1–30 than 31–60 |
| Recurrence | 4 | For the index principal diagnosis prefix, prior distinct dates, recent dates, days since last appearance (366 if absent), and prior inpatient occurrence |
| Procedures | 7 | Historical inpatient procedure codes, two-digit groups, dates and recent codes, plus index codes, groups and codes absent from history |
| Interactions | 6 | Pairwise products of selected prior-year chronic condition flags |

[Feature definitions and fixed lists](codes19.py) · [Experiment runner](run_fix19.py) · [Aggregate results](../benchmarks/fix19.json)

All history windows cover days 1–365 before admission. Inpatient history uses discharge dates after merging segments. Outpatient and carrier records require a valid start and end, and use the end date. A diagnosis prefix counts once per date across all three sources. We use claim-level diagnosis fields, keeping numeric and V codes and excluding placeholders and E codes. Procedure features use numeric inpatient ICD-9 procedure codes. Recurrence and index procedures assume access to index coding at scoring time. Actual billing availability may lag discharge.

The burden measures describe coding frequency. They have no validated clinical weights. A newly recorded prefix can reflect a coding change. The synthetic data cannot establish disease progression, clinical performance or an upper bound on attainable AUC.

## Comparisons

Each family is added separately to Fix 17. The codes-only run uses all 45 additions alone, including flag interactions. The negative control permutes training labels once with seed 42 and evaluates against unchanged comparison labels. A near-chance result is a sanity check and cannot rule out leakage in the original inputs.

The reduced models omit four inherited timing-sensitive inputs identified in [Fix 18](FIX18.md). The reduced combined model is compared to the reduced baseline. Other differences are relative to Fix 17. AUC intervals use the same 500 paired beneficiary bootstrap draws. They describe evaluation uncertainty for these fits and are unadjusted for multiple comparisons. Hits count positives in the top 3,850 stays. AP means average precision. Smaller Brier scores are better.

## Reproduce

With the [Fix 17 databases](FIX17.md) available, run from the repository root.

```sh
python -m pytest -q
python validation/run_fix19.py
```

The runner writes aggregate checkpoints to `data/fix19/results.json`. The published run cached each sample's extracted inputs locally before fitting. Only aggregate results are committed.

## Results

| Model | ROC-AUC | AUC change (95% interval) | AP | Lift | Hits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.65791 | Reference | 0.11991 | 2.313× | 599 | 0.061424 |
| combined | 0.65755 | -0.00035 (-0.00236, +0.00148) | 0.12114 | 2.305× | 597 | 0.061404 |
| diagnoses | 0.65701 | -0.00089 (-0.00264, +0.00081) | 0.12084 | 2.286× | 592 | 0.061411 |
| burden | 0.65707 | -0.00084 (-0.00221, +0.00048) | 0.12078 | 2.290× | 593 | 0.061418 |
| change | 0.65792 | +0.00001 (-0.00114, +0.00111) | 0.11994 | 2.278× | 590 | 0.061424 |
| recurrence | 0.65699 | -0.00092 (-0.00219, +0.00023) | 0.11989 | 2.344× | 607 | 0.061436 |
| procedures | 0.65748 | -0.00042 (-0.00166, +0.00069) | 0.11977 | 2.324× | 602 | 0.061433 |
| interactions | 0.65740 | -0.00050 (-0.00159, +0.00055) | 0.12015 | 2.274× | 589 | 0.061423 |
| codes only | 0.65068 | -0.00722 (-0.01082, -0.00402) | 0.11825 | 2.239× | 580 | 0.061510 |
| shuffled labels | 0.60036 | -0.05755 (-0.06734, -0.04678) | 0.09954 | 1.838× | 476 | 0.062660 |
| reduced base | 0.65478 | Reference | 0.11969 | 2.321× | 601 | 0.061456 |
| reduced combined | 0.65517 | +0.00038 (-0.00186, +0.00237) | 0.12012 | 2.317× | 600 | 0.061441 |

## Follow-up control

The initial 0.60036 shuffled-label AUC prompted a repeat with five training-label permutations, each with two CatBoost initialisation settings. Run `python validation/control19.py` to regenerate [the control data](../benchmarks/controls19.json). With the original settings the five AUCs ranged from 0.41247 to 0.60036. Starting from the training prevalence also produced wide variation. Independently shuffling the evaluation labels yielded 0.48964–0.51341 across all ten fits. The initial score was sensitive to the permutation. These checks cannot establish the cause of that spread or exclude leakage.

## Decision

Retain Fix 17 as the reference. The full model gained 0.00123 in AP while capturing two fewer positives. The 45 additions alone achieved 0.65069 AUC. Their limited incremental gain is consistent with overlap in the information available to the two feature sets. Recurrence captured eight additional positives but lowered AUC. That exploratory lift result needs a fresh comparison before adoption.
