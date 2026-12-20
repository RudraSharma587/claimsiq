"""Stage 6: 30-day readmission model on inpatient stays.

Label: the beneficiary's next admission starts 0-30 days after this stay's
discharge. Each clm_id is one stay (segments merged). Stays discharged in the
last 30 days of the data are dropped: their outcome is not observable.
Chronic-condition flags come from the previous year's summary, so a flag set
by the stay itself (or the readmission) cannot leak into its own features;
2008 stays have no previous year and are dropped.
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
FEATURES = [
    "age", "is_female", "length_of_stay", "prior_admissions_365d",
    "prior_paid_365d", *CHRONIC_FLAGS,
]
STAYS_SQL = f"""
WITH stays AS (
    SELECT desynpuf_id, clm_id,
           min(coalesce(clm_admsn_dt, clm_from_dt)) AS admit_dt,
           max(coalesce(nch_bene_dschrg_dt, clm_thru_dt)) AS discharge_dt,
           sum(clm_pmt_amt) AS paid
    FROM inpatient_claims GROUP BY desynpuf_id, clm_id
), history AS (
    SELECT *,
           lead(admit_dt) OVER by_admission AS next_admit_dt,
           count(*) OVER prior_year AS prior_admissions_365d,
           coalesce(sum(paid) OVER prior_year, 0) AS prior_paid_365d
    FROM stays
    WINDOW by_admission AS (PARTITION BY desynpuf_id ORDER BY admit_dt, clm_id),
           prior_year AS (PARTITION BY desynpuf_id ORDER BY admit_dt RANGE BETWEEN
                          INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING)
)
SELECT h.desynpuf_id, h.clm_id,
       date_sub('year', b.bene_birth_dt, h.admit_dt) AS age,
       b.bene_sex_ident_cd = '2' AS is_female,
       h.discharge_dt - h.admit_dt AS length_of_stay,
       h.prior_admissions_365d, h.prior_paid_365d,
       {", ".join(f"b.{flag}" for flag in CHRONIC_FLAGS)},
       coalesce(h.next_admit_dt - h.discharge_dt BETWEEN 0 AND 30, false)
           AS readmitted_30d
FROM history h
JOIN beneficiary_summary b
  ON b.desynpuf_id = h.desynpuf_id AND b.year = year(h.admit_dt) - 1
WHERE h.discharge_dt <= DATE '2010-12-31' - INTERVAL 30 DAYS
ORDER BY h.desynpuf_id, h.admit_dt, h.clm_id
"""


def load_stays(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(STAYS_SQL).df()


def pct(series: pd.Series) -> float:
    return round(100 * float(series.mean()), 2)


def main() -> None:
    with duckdb.connect(DB_PATH, read_only=True) as con:
        stays = load_stays(con)
    features = stays[FEATURES].astype(float)
    label = stays["readmitted_30d"].astype(int)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(split.split(features, label, groups=stays["desynpuf_id"]))
    train_people = set(stays["desynpuf_id"].iloc[train])
    test_people = set(stays["desynpuf_id"].iloc[test])
    assert not train_people & test_people, "a beneficiary is in both splits"

    model = XGBClassifier(random_state=SEED)  # library defaults: no tuning
    model.fit(features.iloc[train], label.iloc[train])
    scores = model.predict_proba(features.iloc[test])[:, 1]
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)

    report = {
        "stays": len(stays),
        "stays_train": len(train),
        "stays_test": len(test),
        "beneficiaries_train": len(train_people),
        "beneficiaries_test": len(test_people),
        "readmit_rate_train_pct": pct(label.iloc[train]),
        "readmit_rate_test_pct": pct(label.iloc[test]),
        "auc_test": round(float(roc_auc_score(label.iloc[test], scores)), 4),
        "features": FEATURES,
        "model": "XGBClassifier, library defaults, seed 0",
        "split": "80/20 by beneficiary (GroupShuffleSplit)",
    }
    record("readmission", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
