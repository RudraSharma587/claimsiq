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
        ["100", True, 0, 0, 5, 78, True, False],
        ["101", False, 1, 5500, 4, 78, True, False],
        ["102", False, 2, 8500, 2, 79, True, False],
    ]
