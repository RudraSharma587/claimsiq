from datetime import date
from decimal import Decimal

import duckdb
import pytest

from scripts.build_db import SOURCES, csv_path, load

ALIVE, DIES = "00013D2EFD8E45D1", "0001448457F2ED81"
BENEFICIARY_HEADER = (
    "DESYNPUF_ID,BENE_BIRTH_DT,BENE_DEATH_DT,BENE_SEX_IDENT_CD,BENE_RACE_CD,"
    "BENE_ESRD_IND,SP_STATE_CODE,BENE_COUNTY_CD,BENE_HI_CVRAGE_TOT_MONS,"
    "BENE_SMI_CVRAGE_TOT_MONS,BENE_HMO_CVRAGE_TOT_MONS,PLAN_CVRG_MOS_NUM,"
    "SP_ALZHDMTA,SP_CHF,SP_CHRNKIDN,SP_CNCR,SP_COPD,SP_DEPRESSN,SP_DIABETES,"
    "SP_ISCHMCHT,SP_OSTEOPRS,SP_RA_OA,SP_STRKETIA,MEDREIMB_IP,BENRES_IP,"
    "PPPYMT_IP,MEDREIMB_OP,BENRES_OP,PPPYMT_OP,MEDREIMB_CAR,BENRES_CAR,PPPYMT_CAR"
)


def beneficiary(bene_id: str, death="", esrd="0", chf="2") -> str:
    return (
        f"{bene_id},19230501,{death},2,1,{esrd},01,950,12,12,0,12,"
        f"2,{chf},2,2,2,2,2,2,2,2,2,7000.00,1068.00,0.00,30.00,0.00,0.00,"
        "1790.00,450.00,0.00"
    )


def fixture(year_2010_id: str) -> dict[str, list[str]]:
    return {
        "beneficiary_summary": [
            f"{BENEFICIARY_HEADER}\n{beneficiary(ALIVE)}\n{beneficiary(DIES)}",
            f"{BENEFICIARY_HEADER}\n{beneficiary(ALIVE)}\n"
            f"{beneficiary(DIES, death='20090601')}",
            f"{BENEFICIARY_HEADER}\n{beneficiary(year_2010_id, esrd='Y', chf='1')}",
        ],
        "inpatient_claims": [
            "DESYNPUF_ID,CLM_ID,SEGMENT,CLM_FROM_DT,CLM_THRU_DT,PRVDR_NUM,"
            "CLM_PMT_AMT,CLM_ADMSN_DT,NCH_BENE_PTA_COINSRNC_LBLTY_AM,"
            "NCH_BENE_DSCHRG_DT,ICD9_DGNS_CD_1,ICD9_PRCDR_CD_1,HCPCS_CD_1\n"
            f"{ALIVE},196661176988405,1,20100312,20100313,2600GD,4000.00,"
            "20100312,1068.00,20100313,V5789,0066,"
        ],
        "outpatient_claims": [
            "DESYNPUF_ID,CLM_ID,SEGMENT,CLM_FROM_DT,CLM_THRU_DT,PRVDR_NUM,"
            "CLM_PMT_AMT,ICD9_DGNS_CD_1,HCPCS_CD_1\n"
            f"{ALIVE},542192281063886,1,20080904,20080904,2200MM,50.00,4019,99213"
        ],
        "carrier_claims": [
            "DESYNPUF_ID,CLM_ID,CLM_FROM_DT,CLM_THRU_DT,ICD9_DGNS_CD_1,"
            "PRF_PHYSN_NPI_1,TAX_NUM_1,HCPCS_CD_1,LINE_NCH_PMT_AMT_1\n"
            f"{ALIVE},887733775101433,20080101,20080101,0389,3138795318,"
            "0123456789,99213,50.00",
            "DESYNPUF_ID,CLM_ID,CLM_FROM_DT,CLM_THRU_DT,ICD9_DGNS_CD_1,"
            "PRF_PHYSN_NPI_1,TAX_NUM_1,HCPCS_CD_1,LINE_NCH_PMT_AMT_1\n"
            f"{DIES},887733775101434,20090101,20090101,V5789,3138795319,"
            "0123456780,G0008,20.00",
        ],
        "prescription_drug_events": [
            "DESYNPUF_ID,PDE_ID,SRVC_DT,PROD_SRVC_ID,QTY_DSPNSD_NUM,"
            "DAYS_SUPLY_NUM,PTNT_PAY_AMT,TOT_RX_CST_AMT\n"
            f"{ALIVE},989754991724543,20080913,00093505601,30,30,10.00,50.00"
        ],
    }


def write(raw, files: dict[str, list[str]]) -> None:
    for table, urls in SOURCES.items():
        for url, text in zip(urls, files[table], strict=True):
            csv_path(raw, url).write_text(text + "\n")


def test_load_cleans_types_and_counts_rows(tmp_path):
    write(tmp_path, fixture(year_2010_id=ALIVE))
    db = tmp_path / "claims.duckdb"

    assert load(tmp_path, db) == {
        "beneficiary_summary": 5,
        "inpatient_claims": 1,
        "outpatient_claims": 1,
        "carrier_claims": 2,
        "prescription_drug_events": 1,
    }
    with duckdb.connect(db, read_only=True) as con:
        assert con.execute(
            "SELECT icd9_prcdr_cd_1, icd9_dgns_cd_1, prvdr_num, hcpcs_cd_1,"
            " clm_admsn_dt, clm_pmt_amt, nch_bene_pta_coinsrnc_lblty_am"
            " FROM inpatient_claims"
        ).fetchone() == (
            "0066", "V5789", "2600GD", None,
            date(2010, 3, 12), Decimal("4000.00"), Decimal("1068.00"),
        )
        assert con.execute(
            "SELECT year, bene_death_dt, bene_esrd_ind, sp_chf, bene_sex_ident_cd"
            " FROM beneficiary_summary ORDER BY year, desynpuf_id"
        ).fetchall() == [
            (2008, None, False, False, "2"),
            (2008, None, False, False, "2"),
            (2009, None, False, False, "2"),
            (2009, date(2009, 6, 1), False, False, "2"),
            (2010, None, True, True, "2"),
        ]
        assert con.execute(
            "SELECT list(tax_num_1 ORDER BY clm_id),"
            " list(icd9_dgns_cd_1 ORDER BY clm_id) FROM carrier_claims"
        ).fetchone() == (["0123456789", "0123456780"], ["0389", "V5789"])
        assert con.execute(
            "SELECT prod_srvc_id, tot_rx_cst_amt FROM prescription_drug_events"
        ).fetchone() == ("00093505601", Decimal("50.00"))


def test_foreign_beneficiary_file_aborts_without_touching_the_db(tmp_path):
    write(tmp_path, fixture(year_2010_id="FFFFFFFFFFFFFFFF"))
    db = tmp_path / "claims.duckdb"

    with pytest.raises(RuntimeError, match="different sample"):
        load(tmp_path, db)
    assert not db.exists()
