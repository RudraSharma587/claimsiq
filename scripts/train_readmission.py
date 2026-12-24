"""Stage 6: 30-day readmission model on inpatient stays.

Label: the beneficiary's next admission starts 0-30 days after this stay's
discharge. Each clm_id is one stay (segments merged). Stays discharged in the
last 30 days of the data are dropped: their outcome is not observable.

Every feature is known by discharge day: the stay itself, claims in the 365
days before admission, and the beneficiary's previous-year summary (the same
year's summary would include the readmission). 2008 stays have no previous
year and are dropped.

Beneficiaries are split 60/20/20 into train / validation / test. Every
combination of feature set and hyperparameters is trained with early stopping
on validation; the one with the best validation AUC is chosen, and only then
is the test set scored, once.
"""

import json
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from app.db import DB_PATH
from app.results import record

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "readmission.json"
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


def fit(stays, label, features, train, valid, params) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=2000, early_stopping_rounds=50, eval_metric="auc",
        enable_categorical=True, tree_method="hist", random_state=SEED, **params,
    )
    model.fit(stays[features].iloc[train], label.iloc[train],
              eval_set=[(stays[features].iloc[valid], label.iloc[valid])],
              verbose=False)
    return model


def auc(model, stays, label, features, rows) -> float:
    scores = model.predict_proba(stays[features].iloc[rows])[:, 1]
    return round(float(roc_auc_score(label.iloc[rows], scores)), 4)


def pct(series: pd.Series) -> float:
    return round(100 * float(series.mean()), 2)


def main() -> None:
    with duckdb.connect(DB_PATH, read_only=True) as con:
        stays = load_stays(con)
    label = stays["readmitted_30d"].astype(int)
    train, valid, test = split_by_beneficiary(stays)
    groups = [set(stays["desynpuf_id"].iloc[rows]) for rows in (train, valid, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    candidates = []
    for name, columns in FEATURE_SETS.items():
        for params in PARAM_GRID:
            model = fit(stays, label, columns, train, valid, params)
            candidates.append((auc(model, stays, label, columns, valid),
                               name, params, model))
    best_valid, chosen, params, model = max(candidates, key=lambda c: c[0])
    valid_auc = {name: max(c[0] for c in candidates if c[1] == name)
                 for name in FEATURE_SETS}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)

    report = {
        "stays": len(stays),
        "stays_train": len(train),
        "stays_valid": len(valid),
        "stays_test": len(test),
        "beneficiaries_train": len(groups[0]),
        "beneficiaries_valid": len(groups[1]),
        "beneficiaries_test": len(groups[2]),
        "readmit_rate_train_pct": pct(label.iloc[train]),
        "readmit_rate_test_pct": pct(label.iloc[test]),
        "auc_valid_by_feature_set": valid_auc,
        "chosen_feature_set": chosen,
        "chosen_params": params,
        "configurations_tried": len(candidates),
        "auc_valid": best_valid,
        "auc_test": auc(model, stays, label, FEATURE_SETS[chosen], test),
        "trees": model.best_iteration + 1,
        "features": FEATURE_SETS[chosen],
        "model": "XGBClassifier, early stopping on validation AUC, seed 0",
        "split": "60/20/20 by beneficiary; feature set and hyperparameters "
                 "chosen on validation; test scored once",
    }
    record("readmission", report)
    print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2))


if __name__ == "__main__":
    main()
