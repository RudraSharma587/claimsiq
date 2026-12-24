import duckdb
import pandas as pd
import pytest

from validation.codes19 import FAMILIES, PAIRS, history


@pytest.fixture
def con():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE anchors9 AS SELECT 0 idx9,1 desynpuf_id,10 clm_id,
                TIMESTAMP '2010-01-01' adm9 UNION ALL
                SELECT 1,2,11,TIMESTAMP '2010-01-01';
            CREATE TABLE stays9 AS SELECT 1 desynpuf_id, k clm_id,
                DATE '2010-01-01'-a adm9, DATE '2010-01-01'-d dis9
                FROM (VALUES (1,370,365),(2,35,30),(10,0,-3)) t(k,a,d)
        """)
        dx = ','.join(f'icd9_dgns_cd_{j} VARCHAR' for j in range(1,11))
        proc = ','.join(f'icd9_prcdr_cd_{j} VARCHAR' for j in range(1,7))
        db.execute(f'CREATE TABLE inpatient_claims(desynpuf_id INT,clm_id INT,{dx},{proc})')
        for name in ['carrier_claims','outpatient_claims']:
            db.execute(f'CREATE TABLE {name}(desynpuf_id INT,clm_from_dt DATE,clm_thru_dt DATE,{dx})')
        db.execute("""
            INSERT INTO inpatient_claims (desynpuf_id,clm_id,icd9_dgns_cd_1,
                icd9_prcdr_cd_1,icd9_prcdr_cd_2) VALUES
                (1,1,'2500','0123',NULL),(1,2,'2501','0124',NULL),
                (1,10,'4019','0123','4500');
            INSERT INTO carrier_claims (desynpuf_id,clm_from_dt,clm_thru_dt,
                icd9_dgns_cd_1,icd9_dgns_cd_2) VALUES
                (1,'2009-12-02','2009-12-02','2502','OTHER'),
                (1,'2009-12-31','2009-12-31','V580','2503')
        """)
        yield db


def features(db):
    db.execute('DROP TABLE IF EXISTS anchor19')
    x = pd.DataFrame({'sp_'+k: [1.,0.] for pair in PAIRS for k in pair})
    return history(db, x, pd.DataFrame({'principal_dx3':['250',None]}))


def test_duplicate_days_segments_and_prefixes(con):
    x = features(con)
    assert x.shape == (2,45)
    assert list(x) == sum(FAMILIES.values(), [])
    a,b = x.iloc[0],x.iloc[1]
    assert a.unique_prefixes == 2 and a.dx_V58 == 1 and a.dx_401 == 0
    assert a.principal_days == 3 and a.principal_recent == 2 and a.principal_gap == 1
    assert a.persistent_30 == 1 and a.new_30 == 1 and a.principal_prior_ip == 1
    assert a.procedure_groups == 1 and a.procedure_codes == 2 and a.index_unseen == 1
    assert a.chf_chrnkidn == 1 and b.principal_gap == 366 and b.sum() == 366


def test_future_overlap_and_foreign_claims(con):
    before = features(con)
    con.execute("""
        INSERT INTO stays9 VALUES (1,4,'2009-12-20','2010-01-02'),(1,5,'2010-01-10','2010-01-11');
        INSERT INTO inpatient_claims (desynpuf_id,clm_id,icd9_dgns_cd_1,icd9_prcdr_cd_1)
            VALUES (1,4,'486','7712'), (1,5,'410','9912');
        INSERT INTO outpatient_claims (desynpuf_id,clm_from_dt,clm_thru_dt,icd9_dgns_cd_1)
            VALUES (1,'2009-12-31','2010-01-01','4019'),(3,'2009-12-01','2009-12-02','486'),
            (1,'2008-12-31','2008-12-31','410'),(1,'2009-12-30',NULL,'491')
    """)
    pd.testing.assert_frame_equal(before, features(con))
