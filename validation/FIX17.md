# Fix 17 · Does training on more claims help?

The prediction unit is a hospital stay. The outcome uses the same next-admission rule as V1, including same-day admissions. Each expansion adds every eligible stay from one synthetic CMS sample. Sample 1 contributes only its original development beneficiaries. Its original test partition stays excluded.

## Design

- Keep the V1 feature extraction, 51 inputs, median imputation with missing indicators, standardisation and CatBoost settings fixed. Refit preprocessing and model weights on each training set.
- Start with Sample 1 development data, then add Samples 3 through 7 in sequence. Reject overlapping beneficiary IDs across loaded samples before fitting. Sample 8 remains untouched.
- Score every fit on the same 38,501 stays from 27,785 Sample 2 beneficiaries, with 2,590 positive labels. Sample 2 is now a comparison set. Selecting a new model here requires fresh evaluation elsewhere.
- Compute the difference in ROC-AUC from the first fit using the same 500 beneficiary bootstrap draws for each model. The interval shows the 2.5th and 97.5th percentiles of paired differences. It measures evaluation-set uncertainty conditional on these fits. Training randomness, sample order and multiple comparisons are outside its scope.
- Top-decile lift divides the observed positive rate among the highest-scoring 3,850 stays by the overall positive rate. Higher lift and average precision are better. Lower Brier score is better.

## Reproduction

From the repository root with the README dependencies installed, build Sample 1 once if needed, then run the experiment.

```sh
python -m scripts.build_db
python validation/run_fix17.py --through 7
```

Use `--through 2` for the baseline or `--through 3` for the first expansion. No Gemini key is required. Allow about 35 GB of free space for a full run with all raw downloads and databases cached. This run used temporary storage and discarded raw files after each database build.

Each completed fit updates `data/fix17/curve_through_7.json` atomically for the full run. A restart reuses completed databases and recomputes the curve. Check the last training sample before interpreting a partial file. Only aggregate results belong in Git.

The curve follows a single sample order, so training size and sample composition change together. All samples come from the same synthetic source and period. This experiment cannot establish performance on real patients.

## Results

![AUC learning curve](../benchmarks/fix17.svg)

[Aggregate run and model settings](../benchmarks/fix17.json)

| Training stays | ROC-AUC | Paired change vs V1 (95% interval) | AP | Lift | Brier |
|---:|---:|---:|---:|---:|---:|
| 30,744 | 0.65150 | +0.00000 (+0.00000, +0.00000) | 0.11791 | 2.228× | 0.061533 |
| 69,230 | 0.65456 | +0.00306 (+0.00124, +0.00469) | 0.12005 | 2.301× | 0.061461 |
| 107,248 | 0.65534 | +0.00384 (+0.00180, +0.00561) | 0.12053 | 2.247× | 0.061452 |
| 145,368 | 0.65654 | +0.00504 (+0.00277, +0.00703) | 0.11986 | 2.236× | 0.061438 |
| 183,954 | 0.65698 | +0.00548 (+0.00335, +0.00752) | 0.12071 | 2.282× | 0.061423 |
| 222,516 | 0.65791 | +0.00641 (+0.00420, +0.00872) | 0.11991 | 2.313× | 0.061424 |
