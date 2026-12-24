import duckdb

from scripts.train_readmission import load_stays


def test_labels_and_features(claims_db):
    with duckdb.connect(claims_db, read_only=True) as con:
        stays = load_stays(con)
    rows = stays[["clm_id", "readmitted_30d", "prior_admissions_365d",
                  "prior_paid_365d", "length_of_stay", "age", "is_female",
                  "sp_chf"]].values.tolist()
    # 103 is a 2008 stay (no prior-year flags); 104 ends in the last 30 days.
    assert rows == [
        ["100", True, 0, 0, 5, 78, 1, 0],
        ["101", False, 1, 5500, 4, 78, 1, 0],
        ["102", False, 2, 8500, 2, 79, 1, 0],
    ]


def test_history_features_only_look_backwards(claims_db):
    with duckdb.connect(claims_db, read_only=True) as con:
        stays = load_stays(con).set_index("clm_id")
    # Carrier claim on 2009-01-12 and drug fill on 2009-01-20 fall after stay
    # 100's admission (01-10) but before stay 101's (02-01).
    assert stays.loc["100", ["prior_carrier_365d", "prior_rx_365d"]].tolist() == [0, 0]
    assert stays.loc["101", ["prior_carrier_365d", "prior_carrier_paid_365d",
                             "prior_rx_365d", "prior_rx_cost_365d"]].tolist() == [
        1, 50, 1, 50]
    assert stays.loc["102", ["prior_outpatient_365d",
                             "prior_outpatient_paid_365d"]].tolist() == [1, 50]
    assert stays.loc["101", "days_since_last_discharge"] == 17
    assert stays.loc["100", "principal_dx3"] == "428"
    assert stays.loc["101", "procedure_count"] == 1
