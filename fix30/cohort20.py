"""Frozen ClaimsIQ V1 cohort SQL and Fix 16 features for offline use."""
import duckdb
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
SEED = 0
CHRONIC_FLAGS = [
    "sp_alzhdmta", "sp_chf", "sp_chrnkidn", "sp_cncr", "sp_copd", "sp_depressn",
    "sp_diabetes", "sp_ischmcht", "sp_osteoprs", "sp_ra_oa", "sp_strketia",
]
BASELINE_FEATURES = [
    "age", "is_female", "length_of_stay", "prior_admissions_365d",
    "prior_paid_365d", *CHRONIC_FLAGS,
]
CATEGORICAL = ["principal_dx3", "drg", "race"]
FEATURES = [
    *BASELINE_FEATURES, *CATEGORICAL, "esrd", "chronic_count", "stay_paid", "utilization_days", "diagnosis_count",
    "procedure_count", "days_since_last_discharge",
    "prior_outpatient_365d", "prior_outpatient_paid_365d",
    "prior_carrier_365d", "prior_carrier_paid_365d",
    "prior_rx_365d", "prior_rx_cost_365d",
    "prior_year_ip_reimb", "prior_year_op_reimb", "prior_year_car_reimb",
]
PARAM_GRID = [
    {"max_depth": depth, "min_child_weight": weight, "learning_rate": rate}
    for depth in (2, 4, 6) for weight in (1, 10, 50) for rate in (0.03, 0.1)
]
FEATURE_SETS = {
    "original_16": BASELINE_FEATURES,
    "numeric_32": [f for f in FEATURES if f not in CATEGORICAL],
    "all_35": FEATURES,
}


def window(table: str, date_column: str, value: str, name: str) -> str:
    """Count and total of one claim type in the 365 days before admission."""
    return f"""{name} AS (
    SELECT s.desynpuf_id, s.clm_id, count(*) AS n, sum(c.{value}) AS total
    FROM stays s JOIN {table} c ON c.desynpuf_id = s.desynpuf_id
     AND c.{date_column} >= s.admit_dt - INTERVAL 365 DAYS
     AND c.{date_column} < s.admit_dt
    GROUP BY s.desynpuf_id, s.clm_id
)"""


STAYS_SQL = f"""
WITH stays AS (
    SELECT desynpuf_id, clm_id,
           min(coalesce(clm_admsn_dt, clm_from_dt)) AS admit_dt,
           max(coalesce(nch_bene_dschrg_dt, clm_thru_dt)) AS discharge_dt,
           sum(clm_pmt_amt) AS paid,
           arg_min(icd9_dgns_cd_1, segment) AS principal_dx,
           arg_min(clm_drg_cd, segment) AS drg,
           max(clm_utlztn_day_cnt) AS utilization_days,
           max(list_count(list_value(*COLUMNS('^icd9_dgns_cd_\\d+$'))))
               AS diagnosis_count,
           max(list_count(list_value(*COLUMNS('^icd9_prcdr_cd_\\d+$'))))
               AS procedure_count
    FROM inpatient_claims GROUP BY desynpuf_id, clm_id
), history AS (
    SELECT *,
           lead(admit_dt) OVER by_admission AS next_admit_dt,
           admit_dt - lag(discharge_dt) OVER by_admission
               AS days_since_last_discharge,
           count(*) OVER prior_year AS prior_admissions_365d,
           coalesce(sum(paid) OVER prior_year, 0) AS prior_paid_365d
    FROM stays
    WINDOW by_admission AS (PARTITION BY desynpuf_id ORDER BY admit_dt, clm_id),
           prior_year AS (PARTITION BY desynpuf_id ORDER BY admit_dt RANGE BETWEEN
                          INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING)
),
{window("outpatient_claims", "clm_from_dt", "clm_pmt_amt", "outpatient")},
{window("carrier_claims", "clm_from_dt", "clm_pmt_amt", "carrier")},
{window("prescription_drug_events", "srvc_dt", "tot_rx_cst_amt", "rx")}
SELECT h.desynpuf_id, h.clm_id,
       date_sub('year', b.bene_birth_dt, h.admit_dt) AS age,
       b.bene_sex_ident_cd = '2' AS is_female,
       h.discharge_dt - h.admit_dt AS length_of_stay,
       h.prior_admissions_365d, h.prior_paid_365d,
       {", ".join(f"b.{flag}" for flag in CHRONIC_FLAGS)},
       substr(h.principal_dx, 1, 3) AS principal_dx3, h.drg,
       b.bene_race_cd AS race, b.bene_esrd_ind AS esrd,
       {" + ".join(f"b.{flag}::INTEGER" for flag in CHRONIC_FLAGS)} AS chronic_count,
       h.paid AS stay_paid, h.utilization_days, h.diagnosis_count,
       h.procedure_count, h.days_since_last_discharge,
       coalesce(o.n, 0) AS prior_outpatient_365d,
       coalesce(o.total, 0) AS prior_outpatient_paid_365d,
       coalesce(c.n, 0) AS prior_carrier_365d,
       coalesce(c.total, 0) AS prior_carrier_paid_365d,
       coalesce(r.n, 0) AS prior_rx_365d,
       coalesce(r.total, 0) AS prior_rx_cost_365d,
       b.medreimb_ip AS prior_year_ip_reimb, b.medreimb_op AS prior_year_op_reimb,
       b.medreimb_car AS prior_year_car_reimb,
       coalesce(h.next_admit_dt - h.discharge_dt BETWEEN 0 AND 30, false)
           AS readmitted_30d
FROM history h
JOIN beneficiary_summary b
  ON b.desynpuf_id = h.desynpuf_id AND b.year = year(h.admit_dt) - 1
LEFT JOIN outpatient o ON o.desynpuf_id = h.desynpuf_id AND o.clm_id = h.clm_id
LEFT JOIN carrier c ON c.desynpuf_id = h.desynpuf_id AND c.clm_id = h.clm_id
LEFT JOIN rx r ON r.desynpuf_id = h.desynpuf_id AND r.clm_id = h.clm_id
WHERE h.discharge_dt <= DATE '2010-12-31' - INTERVAL 30 DAYS
ORDER BY h.desynpuf_id, h.admit_dt, h.clm_id
"""


def load_stays(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    stays = con.execute(STAYS_SQL).df()
    for column in CATEGORICAL:
        stays[column] = stays[column].astype("category")
    numeric = [f for f in FEATURES if f not in CATEGORICAL]
    stays[numeric] = stays[numeric].astype(float)
    return stays


def split_by_beneficiary(stays: pd.DataFrame):
    people = stays["desynpuf_id"]
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    rest, test = next(outer.split(stays, groups=people))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train, valid = next(inner.split(rest, groups=people.iloc[rest]))
    return rest[train], rest[valid], test


