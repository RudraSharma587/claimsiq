import duckdb
import pandas as pd
import pytest

from validation.temporal18 import FAMILIES, history


@pytest.fixture
def con():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE anchors9 AS SELECT 0 idx9, 1 desynpuf_id, 99 clm_id,
                TIMESTAMP '2010-01-01' adm9 UNION ALL
                SELECT 1,2,100,TIMESTAMP '2010-01-01';
            CREATE TABLE stays9 AS SELECT 1 desynpuf_id, n clm_id,
                DATE '2010-01-01'-a adm9, DATE '2010-01-01'-b dis9
                FROM (VALUES (1,100,90),(2,60,52),(3,50,48)) t(n,a,b);
            CREATE TABLE prescription_drug_events AS
                SELECT 1 desynpuf_id, DATE '2010-01-01'-gap srvc_dt,
                       amount tot_rx_cst_amt, product prod_srvc_id
                FROM (VALUES (1,10,1),(30,20,1),(31,40,2),(365,80,3)) t(gap,amount,product);
            CREATE TABLE carrier_claims AS SELECT desynpuf_id, srvc_dt clm_from_dt,
                srvc_dt clm_thru_dt, tot_rx_cst_amt clm_pmt_amt, prod_srvc_id prf_physn_npi_1
                FROM prescription_drug_events;
            CREATE TABLE outpatient_claims AS SELECT * FROM carrier_claims
        """)
        yield db


def test_windows_and_diversity(con):
    x = history(con, 2)
    assert x.shape == (2, 23)
    assert list(x) == sum(FAMILIES.values(), [])
    a, b = x.iloc[0], x.iloc[1]
    assert a.rx_accel == 1 and a.op_velocity == -10
    assert a.rx_decay_14 == pytest.approx(sum(.5**(k/14) for k in [1,30,31,365]))
    assert a.rx_unique_30 == 1 and a.carrier_unique_365 == 3
    assert a.op_relative == pytest.approx(3 / (1 + 60/335))
    assert a.ip_gap_mean == 25 and a.ip_gap_sd == pytest.approx(450**.5)
    assert a.prior_returns == 2 and a.prior_return_fraction == 1
    assert b.rx_relative == 1 and b.carrier_unique_30 == 0
    assert pd.isna(b.ip_gap_sd) and pd.isna(b.prior_return_fraction)


def test_out_of_window_and_unfinished_events_excluded(con):
    expected = history(con, 2)
    con.execute("""
        INSERT INTO stays9 VALUES (1,5,'2009-12-29','2010-01-02'),
            (1,99,'2010-01-01','2010-01-03'),(1,6,'2010-01-04','2010-01-05');
        INSERT INTO carrier_claims VALUES (1,'2009-12-28','2010-01-01',900,9);
        INSERT INTO outpatient_claims VALUES (1,'2009-12-01',NULL,900,9);
        INSERT INTO prescription_drug_events VALUES
            (1,'2010-01-01',900,9),(1,'2010-01-02',900,9),
            (1,DATE '2010-01-01'-366,900,9),(3,'2009-12-31',900,9)
    """)
    pd.testing.assert_frame_equal(expected, history(con, 2))
