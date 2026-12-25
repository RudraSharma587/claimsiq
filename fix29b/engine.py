"""Isolated ClaimsIQ stay-level SQL experiment. Default run is offline."""
import argparse
import json
import os
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GEMINI_MODEL", "gemini-3.5-flash-lite")
from app import guard, nl2sql
from app.db import Database
from scripts import eval_sql as evaluator

OUT = ROOT / "data" / "fix29"
TARGET = OUT / "experiment.duckdb"
BUILD = """
CREATE TABLE hospital_stays AS
WITH stays AS (
 SELECT desynpuf_id, clm_id, min(clm_admsn_dt) AS admit_dt,
        max(nch_bene_dschrg_dt) AS discharge_dt, sum(clm_pmt_amt) AS paid,
        count(*) AS segment_count
 FROM inpatient_claims GROUP BY desynpuf_id, clm_id
), history AS (
 SELECT *, lag(discharge_dt) OVER
 (PARTITION BY desynpuf_id ORDER BY admit_dt, clm_id) AS previous_discharge_dt
 FROM stays
)
SELECT *, discharge_dt - admit_dt AS length_days,
       admit_dt - previous_discharge_dt AS gap_days,
       (admit_dt - previous_discharge_dt BETWEEN 0 AND 30) AS readmitted_30d
FROM history
"""
CHECKS = {
    114: "SELECT avg(paid) FROM hospital_stays",
    119: "SELECT quarter(clm_admsn_dt), count(DISTINCT clm_id) FROM inpatient_claims WHERE year(clm_admsn_dt)=2010 GROUP BY 1 ORDER BY 1",
    124: "SELECT median(length_days) FROM hospital_stays",
    126: "SELECT count(*) FROM hospital_stays WHERE readmitted_30d AND year(admit_dt)=2009",
    130: "SELECT avg(gap_days) FROM hospital_stays",
}


def enable():
    guard.ALLOWED_TABLES = guard.ALLOWED_TABLES | {"hospital_stays"}
    nl2sql.TABLE_NOTES["inpatient_claims"] = (
        "Raw claim segments. Use for claim start date, codes and provider detail. "
        "Multiple rows may belong to one stay. For admission counts by period use DISTINCT clm_id within each period of clm_admsn_dt on this table. Segment admission dates can differ."
    )
    nl2sql.TABLE_NOTES["hospital_stays"] = (
        "Preferred for stay durations, payments and readmissions. One row per "
        "(desynpuf_id,clm_id). admit_dt is earliest segment admission. paid sums "
        "Medicare payments across segments. length_days = discharge minus admission "
        "without adding one. gap_days is days since the preceding stay's discharge "
        "in admission order, NULL for first stays, negative for overlaps. "
        "readmitted_30d marks returning admissions with gap 0 through 30 inclusive. "
        "Use admit_dt for return date. Join beneficiary_summary by person and year."
    )


def build():
    src = ROOT / "data" / "claims.duckdb"
    if not src.is_file():
        raise SystemExit("Missing data/claims.duckdb. Run python -m scripts.build_db first.")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "building.duckdb"
    if tmp.exists() or Path(str(tmp)+".wal").exists():
        raise SystemExit("An unfinished build exists in data/fix29. Check for another running process before moving building.duckdb and its WAL.")
    with duckdb.connect(str(tmp)) as con:
        con.execute("ATTACH '" + str(src).replace("'", "''") + "' AS original (READ_ONLY)")
        for name in ("inpatient_claims", "outpatient_claims", "beneficiary_summary",
                     "prescription_drug_events", "carrier_claims"):
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM original.main.{name}")
        con.execute(BUILD)
    return tmp


def check(path):
    questions = json.loads((ROOT/"eval/questions_holdout.json").read_text(encoding="utf-8-sig"))
    db = Database(path)
    try:
        if "hospital_stays:" not in nl2sql.describe_schema(db):
            raise RuntimeError("Stay schema missing")
        counts = db.run("SELECT count(*), sum(segment_count), count(*) FILTER (WHERE segment_count>1) FROM hospital_stays")[1][0]
        if counts[1] != db.run("SELECT count(*) FROM inpatient_claims")[1][0][0]:
            raise RuntimeError("Segment count mismatch")
        print("Stays, raw rows, multi-row stays:", counts)
        print("2010 quarterly admissions by earliest stay date:", db.run(
            "SELECT quarter(admit_dt), count(*) FROM hospital_stays WHERE year(admit_dt)=2010 GROUP BY 1 ORDER BY 1")[1])
        print("2010 quarterly counts by recorded segment date:", db.run(CHECKS[119])[1])
        passed = []
        for item in questions:
            i = item["id"]
            if i not in CHECKS:
                continue
            gold = db.run(item["sql"])[1]
            rows = db.run(guard.validate(CHECKS[i]))[1]
            ok = evaluator.same_result(gold, rows, evaluator.is_ordered(item["sql"]))
            print(i, "PASS" if ok else "FAIL")
            if ok:
                passed.append(i)
        if set(passed) != set(CHECKS):
            raise RuntimeError("Stay SQL differs from the reference. Gemini evaluation stopped.")
        for sql in ("DELETE FROM hospital_stays", "SELECT * FROM private_table"):
            try:
                guard.validate(sql)
            except guard.GuardError:
                continue
            raise RuntimeError("Guard regression")
        print("10/10 reference SQL checks passed. This is not Gemini accuracy.")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini", action="store_true", help="Spend API quota on the 30-question regression set")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    enable()
    if args.rebuild or not TARGET.exists():
        print("Building an isolated copy in data/fix29 ...", flush=True)
        tmp = build()
        check(tmp)
        tmp.replace(TARGET)
    else:
        check(TARGET)
    if not args.gemini:
        return
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY first.")
    folder = OUT / ("run_" + "".join(c if c.isalnum() else "_" for c in nl2sql.MODEL))
    folder.mkdir(exist_ok=True)
    questions = (ROOT/"eval/questions_holdout.json").read_bytes()
    qfile = folder/"questions_holdout.json"
    if qfile.exists() and qfile.read_bytes() != questions:
        raise SystemExit("Questions changed. Move the old run directory before starting a new run.")
    qfile.write_bytes(questions)
    evaluator.EVAL_DIR = folder
    evaluator.VARIANTS["full"] = {"db_path": TARGET}
    def save(run, summary):
        log = json.loads((folder/f"{run}_log.json").read_text())
        summary["regression_questions_correct"] = [r["id"] for r in log if r["id"] in CHECKS and r["correct"]]
        summary["misses"] = [r["id"] for r in log if not r["correct"]]
        (folder/"summary.json").write_text(json.dumps(summary, indent=2))
    evaluator.record = save
    sys.argv = ["eval_sql", "--questions", qfile.name, "--tag", "fix29b"]
    evaluator.main()
    print("Share aggregate only:", folder/"summary.json")


if __name__ == "__main__":
    main()
