import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from app.main import create_app
from app.nl2sql import extract_sql
from tests.conftest import FakeLLM


def ask(claims_db, *replies, question="How many inpatient claim records?"):
    llm = FakeLLM(*replies)
    with TestClient(create_app(claims_db, llm=llm)) as client:
        return client.post("/query", json={"question": question}), llm


def test_answers_with_guarded_sql(claims_db):
    response, llm = ask(claims_db, "```sql\nSELECT count(*) AS n FROM inpatient_claims\n```")
    assert response.status_code == 200
    assert response.json() == {
        "sql": "SELECT COUNT(*) AS n FROM inpatient_claims LIMIT 1000",
        "rows": [{"n": 6}],
        "row_count": 1,
    }
    assert len(llm.calls) == 1


def test_prompt_is_built_from_the_real_schema(claims_db):
    _, llm = ask(claims_db, "SELECT 1")
    system = llm.calls[0]["config"].system_instruction
    assert "beneficiary_summary:" in system
    assert "icd9_dgns_cd_1 .. icd9_dgns_cd_10 VARCHAR" in system
    assert "clm_pmt_amt DECIMAL" in system
    assert llm.calls[0]["contents"] == [{
        "role": "user",
        "parts": [{"text": "<question>\nHow many inpatient claim records?\n</question>"}],
    }]


def test_guard_rejection_is_fed_back_once(claims_db):
    response, llm = ask(claims_db, "DROP TABLE inpatient_claims",
                        "SELECT count(*) AS n FROM inpatient_claims")
    assert response.status_code == 200
    retry = llm.calls[1]["contents"]
    assert retry[1] == {"role": "model",
                        "parts": [{"text": "```sql\nDROP TABLE inpatient_claims\n```"}]}
    assert "rejected by the SQL guard" in retry[2]["parts"][0]["text"]


def test_second_guard_rejection_returns_400_with_reason(claims_db):
    response, llm = ask(claims_db, "DROP TABLE inpatient_claims",
                        "SELECT * FROM read_csv('/etc/passwd')")
    assert response.status_code == 400
    assert "table functions are not allowed" in response.json()["detail"]["reason"]
    assert len(llm.calls) == 2


def test_database_error_gets_one_retry(claims_db):
    response, llm = ask(claims_db, "SELECT no_such_column FROM inpatient_claims",
                        "SELECT count(*) AS n FROM outpatient_claims")
    assert response.status_code == 200
    assert response.json()["rows"] == [{"n": 2}]
    assert "DuckDB error" in llm.calls[1]["contents"][2]["parts"][0]["text"]


def test_values_are_json_friendly(claims_db):
    response, _ = ask(claims_db, "SELECT clm_pmt_amt, clm_admsn_dt FROM "
                                 "inpatient_claims WHERE clm_id = 101")
    assert response.json()["rows"] == [{"clm_pmt_amt": 3000.0,
                                        "clm_admsn_dt": "2009-02-01"}]


def test_empty_question_is_rejected(claims_db):
    response, llm = ask(claims_db, question="")
    assert response.status_code == 422
    assert llm.calls == []


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1\n```\nDone") == "SELECT 1"
    assert extract_sql("```\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("  SELECT 3  ") == "SELECT 3"


def test_missing_api_key_returns_503(claims_db, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with TestClient(create_app(claims_db)) as client:
        response = client.post("/query", json={"question": "How many claims?"})
    assert response.status_code == 503


@pytest.mark.parametrize("error, status", [
    (errors.ClientError(429, {"error": {"code": 429, "message": "quota",
                                        "status": "RESOURCE_EXHAUSTED"}}), 429),
    (errors.ServerError(503, {"error": {"code": 503, "message": "busy",
                                        "status": "UNAVAILABLE"}}), 503),
    (errors.ServerError(500, {"error": {"code": 500, "message": "boom",
                                        "status": "INTERNAL"}}), 502),
])
def test_retryable_model_errors_pass_through(claims_db, error, status):
    response, _ = ask(claims_db, error)
    assert response.status_code == status


def test_without_retry_the_first_guard_rejection_is_final(claims_db):
    llm = FakeLLM("DROP TABLE inpatient_claims")
    with TestClient(create_app(claims_db, llm=llm, attempts=1)) as client:
        response = client.post("/query", json={"question": "Drop it"})
    assert response.status_code == 400
    assert len(llm.calls) == 1


def test_schema_notes_can_be_left_out_of_the_prompt(claims_db):
    llm = FakeLLM("SELECT 1")
    with TestClient(create_app(claims_db, llm=llm, schema_notes=False)) as client:
        client.post("/query", json={"question": "Anything"})
    system = llm.calls[0]["config"].system_instruction
    assert "one row per beneficiary per calendar year" not in system
    assert "beneficiary_summary:" in system and "clm_pmt_amt DECIMAL" in system
