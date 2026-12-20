import duckdb
import pytest
from fastapi.testclient import TestClient

from app.db import Database, QueryTimeout
from app.main import create_app
from tests.conftest import FakeLLM


@pytest.fixture
def client(claims_db):
    with TestClient(create_app(claims_db, llm=FakeLLM())) as test_client:
        yield test_client


def test_cost_by_year(client):
    response = client.get("/cost-by-year")
    assert response.status_code == 200
    assert response.json() == [
        {"year": 2008, "claim_type": "carrier", "claims": 1, "paid": 15.0},
        {"year": 2008, "claim_type": "inpatient", "claims": 1, "paid": 2000.0},
        {"year": 2008, "claim_type": "outpatient", "claims": 1, "paid": 70.0},
        {"year": 2009, "claim_type": "carrier", "claims": 1, "paid": 50.0},
        {"year": 2009, "claim_type": "inpatient", "claims": 3, "paid": 9500.0},
        {"year": 2009, "claim_type": "outpatient", "claims": 1, "paid": 50.0},
        {"year": 2010, "claim_type": "inpatient", "claims": 1, "paid": 700.0},
    ]


def test_cost_by_year_filters_claim_type(client):
    rows = client.get("/cost-by-year", params={"claim_type": "outpatient"}).json()
    assert [(r["year"], r["paid"]) for r in rows] == [(2008, 70.0), (2009, 50.0)]


def test_top_diagnoses_ranks_by_paid_across_claim_types(client):
    rows = client.get("/top-diagnoses", params={"year": 2009, "limit": 2}).json()
    assert rows == [
        {"icd9_code": "4280", "claims": 3, "paid": 6550.0},
        {"icd9_code": "V5789", "claims": 1, "paid": 3000.0},
    ]


def test_utilization_by_age_band(client):
    rows = client.get("/utilization-by-age-band", params={"year": 2009}).json()
    assert rows == [
        {"year": 2009, "age_band": "<65", "beneficiaries": 1, "inpatient_stays": 0,
         "stays_per_1000": 0.0, "inpatient_paid": 0.0},
        {"year": 2009, "age_band": "75-84", "beneficiaries": 1, "inpatient_stays": 3,
         "stays_per_1000": 3000.0, "inpatient_paid": 9500.0},
    ]


@pytest.mark.parametrize("path, params", [
    ("/cost-by-year", {"claim_type": "dental"}),
    ("/top-diagnoses", {"year": 2007}),
    ("/top-diagnoses", {"limit": 0}),
    ("/utilization-by-age-band", {"year": "2009; DROP TABLE x"}),
])
def test_invalid_parameters_are_rejected(client, path, params):
    assert client.get(path, params=params).status_code == 422


def test_database_is_read_only_and_cut_off_from_files(claims_db):
    db = Database(claims_db)
    with pytest.raises(duckdb.Error):
        db.run("DELETE FROM inpatient_claims")
    with pytest.raises(duckdb.PermissionException):
        db.run("SELECT * FROM read_csv('/etc/hosts')")
    with pytest.raises(duckdb.Error):
        db.run("SET enable_external_access = true")
    db.close()


def test_slow_query_is_interrupted(claims_db):
    db = Database(claims_db)
    with pytest.raises(QueryTimeout):
        db.run("SELECT count(*) FROM range(10000000000)", timeout=0.2)
    assert db.run("SELECT 1")[1] == [(1,)]
    db.close()
