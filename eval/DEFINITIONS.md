# Metric definitions

The gold SQL in `questions.json` and `questions_holdout.json` follows these
definitions. A question that names a different date or measure overrides them.

- **Claim year**: the year of `clm_from_dt` (claim start). Drug fills use
  `srvc_dt`. Grouping by year keeps rows with a missing date as their own group.
- **Payment, spending, cost of claims**: `sum(clm_pmt_amt)` from the claims
  tables. The yearly `medreimb_*` totals in `beneficiary_summary` are used only
  when a question asks for them.
- **Drug cost**: `tot_rx_cst_amt`. **Out of pocket**: `ptnt_pay_amt`.
- **Outpatient or physician claim**: one row.
- **Hospital stay, admission, hospitalization**: one distinct `clm_id` in
  `inpatient_claims`. Its admission is the earliest `clm_admsn_dt`, its
  discharge the latest `nch_bene_dschrg_dt`, its payment the sum over segments.
  **Claim record**: one row.
- **Length of stay**: discharge date minus admission date, in days.
- **30-day readmission**: a stay admitted 0 to 30 days after the same
  beneficiary's previous stay's discharge.
- **People in a year**: rows of `beneficiary_summary` for that year. Facts about
  a person in year Y (age, sex, conditions) come from their year-Y row, joined
  on `desynpuf_id` and `year`.
- **Age in year Y**: Y minus the birth year.
- **Percent**: 0 to 100.
