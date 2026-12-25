"""Fix 29B. Reuse the isolated Fix 29 database and test date and output rules."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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

