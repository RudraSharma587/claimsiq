"""A tiny claims database built by the real loader from CSVs that carry the
full CMS headers, so every test runs against the production schema."""

from types import SimpleNamespace

import pytest

from scripts.build_db import SOURCES, csv_path, load


def numbered(stem: str, count: int) -> list[str]:
    return [f"{stem}_{i}" for i in range(1, count + 1)]


CHRONIC = [
    "SP_ALZHDMTA", "SP_CHF", "SP_CHRNKIDN", "SP_CNCR", "SP_COPD", "SP_DEPRESSN",
    "SP_DIABETES", "SP_ISCHMCHT", "SP_OSTEOPRS", "SP_RA_OA", "SP_STRKETIA",
]
CLAIM_HEAD = [
    "DESYNPUF_ID", "CLM_ID", "SEGMENT", "CLM_FROM_DT", "CLM_THRU_DT", "PRVDR_NUM",
    "CLM_PMT_AMT", "NCH_PRMRY_PYR_CLM_PD_AMT", "AT_PHYSN_NPI", "OP_PHYSN_NPI",
    "OT_PHYSN_NPI",
]
HEADERS = {
    "beneficiary_summary": [
        "DESYNPUF_ID", "BENE_BIRTH_DT", "BENE_DEATH_DT", "BENE_SEX_IDENT_CD",
        "BENE_RACE_CD", "BENE_ESRD_IND", "SP_STATE_CODE", "BENE_COUNTY_CD",
        "BENE_HI_CVRAGE_TOT_MONS", "BENE_SMI_CVRAGE_TOT_MONS",
        "BENE_HMO_CVRAGE_TOT_MONS", "PLAN_CVRG_MOS_NUM", *CHRONIC,
        "MEDREIMB_IP", "BENRES_IP", "PPPYMT_IP", "MEDREIMB_OP", "BENRES_OP",
        "PPPYMT_OP", "MEDREIMB_CAR", "BENRES_CAR", "PPPYMT_CAR",
    ],
    "inpatient_claims": [
        *CLAIM_HEAD, "CLM_ADMSN_DT", "ADMTNG_ICD9_DGNS_CD",
        "CLM_PASS_THRU_PER_DIEM_AMT", "NCH_BENE_IP_DDCTBL_AMT",
        "NCH_BENE_PTA_COINSRNC_LBLTY_AM", "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM",
        "CLM_UTLZTN_DAY_CNT", "NCH_BENE_DSCHRG_DT", "CLM_DRG_CD",
        *numbered("ICD9_DGNS_CD", 10), *numbered("ICD9_PRCDR_CD", 6),
        *numbered("HCPCS_CD", 45),
    ],
    "outpatient_claims": [
        *CLAIM_HEAD, "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM",
        *numbered("ICD9_DGNS_CD", 10), *numbered("ICD9_PRCDR_CD", 6),
        "NCH_BENE_PTB_DDCTBL_AMT", "NCH_BENE_PTB_COINSRNC_AMT",
        "ADMTNG_ICD9_DGNS_CD", *numbered("HCPCS_CD", 45),
    ],
    "carrier_claims": [
        "DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT", "CLM_THRU_DT",
        *numbered("ICD9_DGNS_CD", 8),
        *[column for stem in (
            "PRF_PHYSN_NPI", "TAX_NUM", "HCPCS_CD", "LINE_NCH_PMT_AMT",
            "LINE_BENE_PTB_DDCTBL_AMT", "LINE_BENE_PRMRY_PYR_PD_AMT",
            "LINE_COINSRNC_AMT", "LINE_ALOWD_CHRG_AMT", "LINE_PRCSG_IND_CD",
            "LINE_ICD9_DGNS_CD",
        ) for column in numbered(stem, 13)],
    ],
    "prescription_drug_events": [
        "DESYNPUF_ID", "PDE_ID", "SRVC_DT", "PROD_SRVC_ID", "QTY_DSPNSD_NUM",
        "DAYS_SUPLY_NUM", "PTNT_PAY_AMT", "TOT_RX_CST_AMT",
    ],
}
B1, B2 = "00013D2EFD8E45D1", "0001448457F2ED81"


def bene(bene_id: str, birth: str, sex: str, death: str = "", chf: int = 2) -> dict:
    return {
        "DESYNPUF_ID": bene_id, "BENE_BIRTH_DT": birth, "BENE_DEATH_DT": death,
        "BENE_SEX_IDENT_CD": sex, "BENE_RACE_CD": "1", "BENE_ESRD_IND": "0",
        "SP_STATE_CODE": "01", **dict.fromkeys(CHRONIC, 2), "SP_CHF": chf,
        "MEDREIMB_IP": "1000.00", "MEDREIMB_OP": "50.00", "MEDREIMB_CAR": "20.00",
    }


def stay(clm_id: int, bene_id: str, start: str, end: str, paid: str, dx: str,
         segment: int = 1, **extra) -> dict:
    dates = {"CLM_ADMSN_DT": start, "NCH_BENE_DSCHRG_DT": end} if segment == 1 else {}
    return {
        "DESYNPUF_ID": bene_id, "CLM_ID": clm_id, "SEGMENT": segment,
        "CLM_FROM_DT": start, "CLM_THRU_DT": end, "PRVDR_NUM": "2600GD",
        "CLM_PMT_AMT": paid, "ICD9_DGNS_CD_1": dx, **dates, **extra,
    }


# One list of rows per source file, in SOURCES order.
FILES = {
    "beneficiary_summary": [
        [bene(B1, "19300501", "2"), bene(B2, "19500301", "1")],
        [bene(B1, "19300501", "2", chf=1),
         bene(B2, "19500301", "1", death="20090601")],
        [bene(B1, "19300501", "2", chf=1)],
    ],
    "inpatient_claims": [[
        stay(100, B1, "20090110", "20090115", "5000.00", "4280"),
        stay(100, B1, "20090114", "20090115", "500.00", "4280", segment=2),
        stay(101, B1, "20090201", "20090205", "3000.00", "V5789",
             ICD9_PRCDR_CD_1="0066"),
        stay(102, B1, "20090601", "20090603", "1000.00", "4280"),
        stay(103, B2, "20080301", "20080304", "2000.00", "486"),
        stay(104, B1, "20101210", "20101212", "700.00", "4280"),
    ]],
    "outpatient_claims": [[
        {"DESYNPUF_ID": B1, "CLM_ID": 200, "SEGMENT": 1, "CLM_FROM_DT": "20090301",
         "CLM_THRU_DT": "20090301", "CLM_PMT_AMT": "50.00", "ICD9_DGNS_CD_1": "4019"},
        {"DESYNPUF_ID": B2, "CLM_ID": 201, "SEGMENT": 1, "CLM_FROM_DT": "20080505",
         "CLM_THRU_DT": "20080505", "CLM_PMT_AMT": "70.00", "ICD9_DGNS_CD_1": "4019"},
    ]],
    "carrier_claims": [
        [{"DESYNPUF_ID": B1, "CLM_ID": 300, "CLM_FROM_DT": "20090112",
          "CLM_THRU_DT": "20090112", "ICD9_DGNS_CD_1": "4280",
          "LINE_NCH_PMT_AMT_1": "20.00", "LINE_NCH_PMT_AMT_2": "30.00"}],
        [{"DESYNPUF_ID": B2, "CLM_ID": 301, "CLM_FROM_DT": "20080401",
          "CLM_THRU_DT": "20080401", "ICD9_DGNS_CD_1": "486",
          "LINE_NCH_PMT_AMT_1": "15.00"}],
    ],
    "prescription_drug_events": [[
        {"DESYNPUF_ID": B1, "PDE_ID": 400, "SRVC_DT": "20090120",
         "PROD_SRVC_ID": "00093505601", "QTY_DSPNSD_NUM": "30",
         "DAYS_SUPLY_NUM": "30", "PTNT_PAY_AMT": "10.00", "TOT_RX_CST_AMT": "50.00"},
    ]],
}


@pytest.fixture(scope="session")
def claims_db(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    for table, urls in SOURCES.items():
        for url, rows in zip(urls, FILES[table], strict=True):
            header = HEADERS[table]
            lines = [",".join(header)]
            lines += [",".join(str(row.get(c, "")) for c in header) for row in rows]
            csv_path(raw, url).write_text("\n".join(lines) + "\n")
    db = raw / "claims.duckdb"
    load(raw, db)
    return db


class FakeLLM:
    """Stands in for google.genai.Client: replays scripted answers or errors."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self.generate))

    async def generate(self, **request):
        self.calls.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=20,
                                thoughts_token_count=0, cached_content_token_count=0)
        return SimpleNamespace(text=reply, usage_metadata=usage)
