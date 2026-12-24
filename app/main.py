"""ClaimsIQ API.

Analytics endpoints are sync, so FastAPI runs them in its threadpool: DuckDB
work is CPU-bound and releases the GIL. /query is async because its slow part,
the Gemini call, is I/O-bound; its DuckDB step is pushed to the threadpool.
"""

import os
from contextlib import asynccontextmanager
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, HTTPException, Query, Request
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.db import DB_PATH, Database, QueryTimeout
from app.guard import GuardError, validate
from app.nl2sql import SqlWriter, describe_schema


class ClaimType(StrEnum):
    inpatient = "inpatient"
    outpatient = "outpatient"
    carrier = "carrier"


CLAIMS = """claims AS (
    SELECT 'inpatient' AS claim_type, desynpuf_id, clm_id, clm_from_dt,
        icd9_dgns_cd_1, clm_pmt_amt FROM inpatient_claims
    UNION ALL SELECT 'outpatient', desynpuf_id, clm_id, clm_from_dt,
        icd9_dgns_cd_1, clm_pmt_amt FROM outpatient_claims
    UNION ALL SELECT 'carrier', desynpuf_id, clm_id, clm_from_dt,
        icd9_dgns_cd_1, clm_pmt_amt FROM carrier_claims
)"""
COST_BY_YEAR = f"""WITH {CLAIMS}
SELECT year(clm_from_dt) AS year, claim_type, count(DISTINCT clm_id) AS claims,
       sum(clm_pmt_amt) AS paid
FROM claims WHERE $claim_type::VARCHAR IS NULL OR claim_type = $claim_type
GROUP BY ALL ORDER BY year, claim_type"""
TOP_DIAGNOSES = f"""WITH {CLAIMS}
SELECT icd9_dgns_cd_1 AS icd9_code, count(DISTINCT clm_id) AS claims,
       sum(clm_pmt_amt) AS paid
FROM claims
WHERE icd9_dgns_cd_1 IS NOT NULL
  AND ($year::INTEGER IS NULL OR year(clm_from_dt) = $year)
  AND ($claim_type::VARCHAR IS NULL OR claim_type = $claim_type)
GROUP BY ALL ORDER BY paid DESC, icd9_code LIMIT $limit"""
AGE_BANDS = """WITH people AS (
    SELECT desynpuf_id, year, year - year(bene_birth_dt) AS age
    FROM beneficiary_summary WHERE $year::INTEGER IS NULL OR year = $year
), stays AS (
    SELECT desynpuf_id, year(clm_from_dt) AS year,
           count(DISTINCT clm_id) AS stays, sum(clm_pmt_amt) AS paid
    FROM inpatient_claims GROUP BY ALL
)
SELECT year,
       CASE WHEN age IS NULL THEN 'unknown' WHEN age < 65 THEN '<65'
            WHEN age < 75 THEN '65-74'
            WHEN age < 85 THEN '75-84' ELSE '85+' END AS age_band,
       count(*) AS beneficiaries,
       coalesce(sum(stays), 0) AS inpatient_stays,
       round(1000.0 * coalesce(sum(stays), 0) / count(*), 1) AS stays_per_1000,
       coalesce(sum(paid), 0) AS inpatient_paid
FROM people LEFT JOIN stays USING (desynpuf_id, year)
GROUP BY ALL ORDER BY year, min(age)"""


class YearCost(BaseModel):
    year: int | None  # None: claim has no start date
    claim_type: ClaimType
    claims: int
    paid: float


class DiagnosisCost(BaseModel):
    icd9_code: str
    claims: int
    paid: float


class AgeBandUse(BaseModel):
    year: int
    age_band: str
    beneficiaries: int
    inpatient_stays: int
    stays_per_1000: float
    inpatient_paid: float


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class QueryResponse(BaseModel):
    sql: str
    rows: list[dict[str, Any]]
    row_count: int


def records(columns: list[str], rows: list[tuple]) -> list[dict[str, Any]]:
    return [
        {c: float(v) if isinstance(v, Decimal) else v for c, v in zip(columns, row)}
        for row in rows
    ]


def create_app(
    db_path: Path = DB_PATH, llm=None, attempts: int = 2, schema_notes: bool = True
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(db_path)
        app.state.db = db
        client = llm
        if client is None and os.environ.get("GEMINI_API_KEY"):
            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        app.state.writer = client and SqlWriter(client, describe_schema(db, schema_notes))
        yield
        db.close()

    app = FastAPI(title="ClaimsIQ", lifespan=lifespan)

    @app.get("/cost-by-year", response_model=list[YearCost])
    def cost_by_year(request: Request, claim_type: ClaimType | None = None):
        return records(*request.app.state.db.run(
            COST_BY_YEAR, {"claim_type": claim_type}))

    @app.get("/top-diagnoses", response_model=list[DiagnosisCost])
    def top_diagnoses(
        request: Request,
        year: int | None = Query(None, ge=2008, le=2010),
        claim_type: ClaimType | None = None,
        limit: int = Query(10, ge=1, le=100),
    ):
        return records(*request.app.state.db.run(
            TOP_DIAGNOSES, {"year": year, "claim_type": claim_type, "limit": limit}))

    @app.get("/utilization-by-age-band", response_model=list[AgeBandUse])
    def utilization_by_age_band(
        request: Request, year: int | None = Query(None, ge=2008, le=2010)
    ):
        return records(*request.app.state.db.run(AGE_BANDS, {"year": year}))

    @app.post("/query", response_model=QueryResponse)
    async def query(body: QueryRequest, request: Request):
        db, writer = request.app.state.db, request.app.state.writer
        if writer is None:
            raise HTTPException(503, "GEMINI_API_KEY is not set")
        failed = None
        for attempt in range(1, attempts + 1):
            try:
                sql = await writer.write(body.question, failed)
            except genai_errors.APIError as error:
                status = error.code if error.code in (429, 503) else 502
                raise HTTPException(status, f"model call failed: {error}") from None
            try:
                safe_sql = validate(sql)
            except GuardError as error:
                failed = (sql, f"rejected by the SQL guard: {error}")
                if attempt == attempts:
                    raise HTTPException(400, {"reason": failed[1], "sql": sql}) from None
                continue
            try:
                columns, rows = await run_in_threadpool(db.run, safe_sql)
            except QueryTimeout as error:
                raise HTTPException(504, str(error)) from None
            except duckdb.Error as error:
                failed = (sql, f"DuckDB error: {error}")
                if attempt == attempts:
                    raise HTTPException(422, {"reason": failed[1], "sql": safe_sql}) from None
                continue
            return QueryResponse(
                sql=safe_sql, rows=records(columns, rows), row_count=len(rows))

    return app


app = create_app()
