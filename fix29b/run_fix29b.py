"""Fix 29B. Reuse the isolated Fix 29 database and test date and output rules."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine as base

def enable():
    base.guard.ALLOWED_TABLES |= {"hospital_stays"}
    base.nl2sql.TABLE_NOTES.update({
        "inpatient_claims": (
            "Claim segments. Default source for hospital activity by year or period. "
            "Use clm_from_dt for period filtering, grouping and beneficiary year joins. "
            "Count distinct clm_id for stays, distinct desynpuf_id for patients, "
            "sum clm_pmt_amt for spending. For per-patient averages total each patient first. "
            "For explicit admission-date counts use distinct clm_id by clm_admsn_dt."
        ),
        "hospital_stays": (
            "One row per beneficiary and claim. Use for per-stay payment (paid), "
            "length_days (discharge minus admission), intervals and readmissions. "
            "admit_dt is earliest admission, not claim start. gap_days is days from "
            "prior discharge, NULL for first stay, negative for overlaps. readmitted_30d "
            "flags returning admissions with gap 0-30 inclusive, dated by admit_dt."
        ),
    })
    base.nl2sql.SYSTEM = base.nl2sql.SYSTEM.replace("Schema:", """- For hospital activity, hospitalization and spending in a period, use inpatient_claims.clm_from_dt unless admission timing or a stay interval is requested.
- Join beneficiary_summary only for needed attributes, on person and matching year.
- Return only requested columns. Keep intermediate measures inside subqueries. Use numeric months and sort grouped results by the grouping keys unless another order is requested.
Schema:""")

def main():
    if not base.TARGET.is_file():
        raise SystemExit("Run python fix29/run_fix29.py first.")
    if "--rebuild" in sys.argv:
        raise SystemExit("Use the original Fix 29 script for database refreshes.")
    base.OUT = ROOT / "data" / "fix29b"
    base.OUT.mkdir(parents=True, exist_ok=True)
    base.enable = enable
    # These are hand-written regression checks only. The model sees no examples.
    base.CHECKS.update({
        113: "SELECT count(DISTINCT clm_id) FROM inpatient_claims WHERE year(clm_from_dt)=2010",
        118: """SELECT sum(i.clm_pmt_amt) FROM inpatient_claims i JOIN beneficiary_summary b
          ON i.desynpuf_id=b.desynpuf_id AND year(i.clm_from_dt)=b.year
          WHERE b.year=2010 AND b.sp_chrnkidn""",
        122: """WITH totals AS (SELECT i.desynpuf_id,b.sp_diabetes,sum(i.clm_pmt_amt) AS amount
          FROM inpatient_claims i JOIN beneficiary_summary b
          ON i.desynpuf_id=b.desynpuf_id AND year(i.clm_from_dt)=b.year
          WHERE b.year=2009 GROUP BY 1,2)
          SELECT sp_diabetes,avg(amount) FROM totals GROUP BY 1 ORDER BY 1""",
        123: """SELECT count(*) FROM (SELECT desynpuf_id FROM inpatient_claims
          WHERE year(clm_from_dt)=2008 INTERSECT SELECT desynpuf_id FROM inpatient_claims
          WHERE year(clm_from_dt)=2009)""",
        129: """WITH fills AS (SELECT month(srvc_dt) AS m,count(*) AS n FROM prescription_drug_events
          WHERE year(srvc_dt)=2009 GROUP BY 1)
          SELECT m,n-lag(n) OVER (ORDER BY m) FROM fills ORDER BY m""",
    })
    base.main()

if __name__ == "__main__":
    main()
