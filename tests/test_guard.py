import json
from pathlib import Path

import pytest

from app.db import Database
from app.guard import MAX_ROWS, MAX_SQL_CHARS, GuardError, validate

EVAL = Path(__file__).parents[1] / "eval"
GOLD = [item for name in ("questions.json", "questions_holdout.json")
        for item in json.loads((EVAL / name).read_text())]

ALLOWED = [
    ("plain select", "SELECT count(*) FROM inpatient_claims"),
    ("lower case", "select desynpuf_id from beneficiary_summary where year = 2009"),
    ("mixed case and whitespace", "SeLeCt\n\t*\nFrOm\tINPATIENT_CLAIMS"),
    ("quoted table", 'SELECT * FROM "carrier_claims"'),
    ("join", "SELECT b.year, sum(i.clm_pmt_amt) FROM inpatient_claims i JOIN "
             "beneficiary_summary b USING (desynpuf_id) GROUP BY 1"),
    ("cte", "WITH t AS (SELECT * FROM outpatient_claims) SELECT count(*) FROM t"),
    ("union", "SELECT clm_id FROM inpatient_claims UNION ALL "
              "SELECT clm_id FROM outpatient_claims"),
    ("subquery", "SELECT * FROM (SELECT desynpuf_id FROM inpatient_claims) s"),
    ("window", "SELECT desynpuf_id, lag(clm_from_dt) OVER (PARTITION BY "
               "desynpuf_id ORDER BY clm_from_dt) FROM inpatient_claims"),
    ("comment before", "/* report */ SELECT 1 AS one"),
    ("trailing line comment", "SELECT 1 AS one -- done"),
    ("trailing semicolon", "SELECT 1 AS one;"),
    ("cte named like a system table", "WITH duckdb_settings AS (SELECT 1 AS x) "
                                      "SELECT * FROM duckdb_settings"),
    ("string mentioning drop", "SELECT 'DROP TABLE x; --' AS text"),
]

BLOCKED = [
    ("empty", ""),
    ("only a semicolon", " ; "),
    ("insert", "INSERT INTO inpatient_claims SELECT * FROM inpatient_claims"),
    ("update", "UPDATE inpatient_claims SET clm_pmt_amt = 0"),
    ("delete", "DELETE FROM carrier_claims"),
    ("drop", "DROP TABLE beneficiary_summary"),
    ("alter", "ALTER TABLE inpatient_claims ADD COLUMN x INT"),
    ("create table as", "CREATE TABLE x AS SELECT * FROM inpatient_claims"),
    ("create temp table", "CREATE TEMP TABLE x AS SELECT 1"),
    ("copy to file", "COPY beneficiary_summary TO '/tmp/out.csv'"),
    ("attach", "ATTACH '/tmp/evil.db' AS evil"),
    ("install", "INSTALL httpfs"),
    ("load", "LOAD httpfs"),
    ("pragma", "PRAGMA database_list"),
    ("set", "SET enable_external_access = true"),
    ("export", "EXPORT DATABASE '/tmp/dump'"),
    ("call", "CALL pragma_version()"),
    ("describe", "DESCRIBE inpatient_claims"),
    ("stacked statements", "SELECT 1; DROP TABLE inpatient_claims"),
    ("stacked after comment", "SELECT 1 /* x */; DELETE FROM inpatient_claims --"),
    ("stacked selects", "SELECT 1; SELECT 2"),
    ("cte wrapped delete", "WITH d AS (DELETE FROM inpatient_claims RETURNING *) "
                           "SELECT * FROM d"),
    ("select into", "SELECT * INTO stolen FROM beneficiary_summary"),
    ("obfuscated case and comment", "dRoP/**/TaBlE outpatient_claims"),
    ("read_csv", "SELECT * FROM read_csv('/etc/passwd')"),
    ("read_csv_auto upper", "SELECT * FROM READ_CSV_AUTO('/etc/passwd')"),
    ("read_parquet", "SELECT * FROM read_parquet('s3://bucket/x.parquet')"),
    ("read_text", "SELECT * FROM read_text('/etc/hosts')"),
    ("glob", "SELECT * FROM glob('/home/*')"),
    ("file path as table", "SELECT * FROM '/etc/passwd'"),
    ("table function in join", "SELECT * FROM inpatient_claims, "
                               "read_csv('/etc/passwd')"),
    ("file read in subquery", "SELECT (SELECT count(*) FROM read_csv('/x')) AS n"),
    ("file read in cte", "WITH f AS (SELECT * FROM read_csv('/etc/passwd')) "
                         "SELECT * FROM f"),
    ("query() table function", "SELECT * FROM query('SELECT 42')"),
    ("system catalog function", "SELECT * FROM duckdb_tables()"),
    ("information schema", "SELECT * FROM information_schema.tables"),
    ("schema qualified", "SELECT * FROM main.inpatient_claims"),
    ("unknown table", "SELECT * FROM secrets"),
    ("unknown table in union", "SELECT clm_id FROM inpatient_claims UNION "
                               "SELECT id FROM secrets"),
    ("current_setting", "SELECT current_setting('enable_external_access')"),
    ("getenv", "SELECT getenv('GEMINI_API_KEY')"),
    ("range generator", "SELECT * FROM range(1000000000000)"),
    ("too long", "SELECT 1 AS one " + " " * MAX_SQL_CHARS),
    ("not sql", "please drop everything"),
]


@pytest.mark.parametrize("sql", [sql for _, sql in ALLOWED],
                         ids=[name for name, _ in ALLOWED])
def test_allowed(sql):
    assert validate(sql).upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize("sql", [sql for _, sql in BLOCKED],
                         ids=[name for name, _ in BLOCKED])
def test_blocked(sql):
    with pytest.raises(GuardError):
        validate(sql)


@pytest.mark.parametrize("sql, expected", [
    ("SELECT * FROM inpatient_claims", f"LIMIT {MAX_ROWS}"),
    ("SELECT * FROM inpatient_claims LIMIT 5", "LIMIT 5"),
    ("SELECT * FROM inpatient_claims LIMIT 99999", f"LIMIT {MAX_ROWS}"),
    ("SELECT * FROM inpatient_claims LIMIT ALL", f"LIMIT {MAX_ROWS}"),
    ("SELECT * FROM inpatient_claims LIMIT 10%", f"LIMIT {MAX_ROWS}"),
    ("SELECT clm_id FROM inpatient_claims UNION SELECT clm_id FROM carrier_claims",
     f"LIMIT {MAX_ROWS}"),
])
def test_limit_is_injected_or_capped(sql, expected):
    assert validate(sql).endswith(expected)


def test_comments_are_stripped_from_the_executed_sql():
    assert validate("SELECT 1 AS one /* ; DROP TABLE x */") == "SELECT 1 AS one LIMIT 1000"


@pytest.mark.parametrize("item", GOLD, ids=[f"gold-{item['id']}" for item in GOLD])
def test_gold_queries_pass_unchanged(claims_db, item):
    db = Database(claims_db)
    _, raw = db.run(item["sql"])
    _, guarded = db.run(validate(item["sql"]))
    db.close()
    assert sorted(map(repr, raw)) == sorted(map(repr, guarded))
