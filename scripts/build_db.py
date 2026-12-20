"""Stage 1: download CMS DE-SynPUF Sample 1 and load it into DuckDB.

Downloads are cached in data/raw/. The database is rebuilt on every run and
swapped in atomically, so a failed run never leaves a half-built file behind.
"""

import csv
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

import duckdb

from app.results import record

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "claims.duckdb"

CMS = "https://www.cms.gov/research-statistics-data-and-systems/"
PUF = CMS + "downloadable-public-use-files/synpufs/downloads/"
BULK = "https://downloads.cms.gov/files/"

# The links on the CMS Sample 1 page. Its 2010 link carries Sample 20's file
# name, so check_sample() proves the contents belong to Sample 1.
SOURCES = {
    "beneficiary_summary": [
        PUF + "de1_0_2008_beneficiary_summary_file_sample_1.zip",
        PUF + "de1_0_2009_beneficiary_summary_file_sample_1.zip",
        CMS + "statistics-trends-and-reports/synpufs/downloads/"
        "de1_0_2010_beneficiary_summary_file_sample_20.zip",
    ],
    "inpatient_claims": [PUF + "de1_0_2008_to_2010_inpatient_claims_sample_1.zip"],
    "outpatient_claims": [PUF + "de1_0_2008_to_2010_outpatient_claims_sample_1.zip"],
    "carrier_claims": [
        BULK + "DE1_0_2008_to_2010_Carrier_Claims_Sample_1A.zip",
        BULK + "DE1_0_2008_to_2010_Carrier_Claims_Sample_1B.zip",
    ],
    "prescription_drug_events": [
        BULK + "DE1_0_2008_to_2010_Prescription_Drug_Events_Sample_1.zip",
    ],
}

# No column type is left to the CSV sniffer: first matching rule wins and an
# unknown column stops the load. Codes stay text (leading zeros, V-codes).
TYPE_RULES = (
    (re.compile(r"_dt$"), "DATE"),
    (re.compile(r"(_cd|_code|_id|_ind|_npi|^prvdr_num|^tax_num)(_\d+)?$"), "VARCHAR"),
    (re.compile(r"_amt?(_\d+)?$|^(medreimb|benres|pppymt)_"), "DECIMAL(12,2)"),
    (re.compile(r"^qty_dspnsd_num$"), "DOUBLE"),
    (re.compile(r"^(segment|sp_\w+)$|_cnt$|_mons$|_num$"), "INTEGER"),
)
CHRONIC_FLAGS = (
    "sp_alzhdmta", "sp_chf", "sp_chrnkidn", "sp_cncr", "sp_copd", "sp_depressn",
    "sp_diabetes", "sp_ischmcht", "sp_osteoprs", "sp_ra_oa", "sp_strketia",
)
SCAN = (
    "read_csv($files, header = true, normalize_names = true,"
    " dateformat = '%Y%m%d', types = $types)"
)


def csv_path(raw_dir: Path, url: str) -> Path:
    return raw_dir / Path(urlsplit(url).path).with_suffix(".csv").name


def write_atomic(source: BinaryIO, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    with partial.open("wb") as sink:
        shutil.copyfileobj(source, sink)
    partial.replace(target)


def fetch(url: str, raw_dir: Path) -> None:
    target = csv_path(raw_dir, url)
    if target.exists():
        return
    archive = target.with_suffix(".zip")
    if not archive.exists():
        with urlopen(url, timeout=60) as response:
            write_atomic(response, archive)
    with ZipFile(archive) as bundle:
        members = [n for n in bundle.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{archive.name}: expected one CSV, got {members}")
        with bundle.open(members[0]) as member:
            write_atomic(member, target)


def download(raw_dir: Path) -> dict[str, BaseException]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    urls = [url for urls in SOURCES.values() for url in urls]
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        futures = {url: pool.submit(fetch, url, raw_dir) for url in urls}
    errors = {url: future.exception() for url, future in futures.items()}
    return {url: error for url, error in errors.items() if error}


def column_type(column: str) -> str:
    name = column.lower()
    for pattern, sql_type in TYPE_RULES:
        if pattern.search(name):
            return sql_type
    raise ValueError(f"no type rule for column {column!r}")


def column_types(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        return {column: column_type(column) for column in next(csv.reader(handle))}


def select_sql(table: str) -> str:
    if table == "carrier_claims":
        # Carrier claims have no claim-level payment: derive it from the lines.
        lines = "list_value(*COLUMNS('^line_nch_pmt_amt_\\d+$'))"
        return (
            f"SELECT *, CAST(coalesce(list_sum({lines}), 0) AS DECIMAL(14,2))"
            f" AS clm_pmt_amt FROM {SCAN}"
        )
    if table != "beneficiary_summary":
        return f"SELECT * FROM {SCAN}"
    flags = ", ".join(f"{flag} = 1 AS {flag}" for flag in CHRONIC_FLAGS)
    return (
        "SELECT CAST(regexp_extract(parse_filename(filename),"
        " '^de1_0_(\\d{4})_beneficiary', 1, 'i') AS SMALLINT) AS year,"
        f" * REPLACE (bene_esrd_ind = 'Y' AS bene_esrd_ind, {flags})"
        f" FROM {SCAN}"
    )


def check_sample(con: duckdb.DuckDBPyConnection) -> None:
    strangers = con.execute(
        "SELECT year, count(*) FROM beneficiary_summary"
        " WHERE year > 2008 AND desynpuf_id NOT IN"
        " (SELECT desynpuf_id FROM beneficiary_summary WHERE year = 2008)"
        " GROUP BY year ORDER BY year"
    ).fetchall()
    if strangers:
        raise RuntimeError(
            f"beneficiaries missing from the 2008 file, (year, count): "
            f"{strangers}. Every Sample 1 beneficiary is drawn from the 2008 "
            "file, so those years' files belong to a different sample."
        )


def load(raw_dir: Path, db_path: Path) -> dict[str, int]:
    building = db_path.with_name(db_path.name + ".tmp")
    for stale in (building, building.with_name(building.name + ".wal")):
        stale.unlink(missing_ok=True)
    counts = {}
    with duckdb.connect(building) as con:
        con.execute("SET preserve_insertion_order = false")
        for table, urls in SOURCES.items():
            files = [str(csv_path(raw_dir, url)) for url in urls]
            (counts[table],) = con.execute(
                f"CREATE TABLE {table} AS {select_sql(table)}",
                {"files": files, "types": column_types(Path(files[0]))},
            ).fetchone()
        check_sample(con)
    building.replace(db_path)
    return counts


def main() -> None:
    failures = download(RAW_DIR)
    if failures:
        print(f"Download failed. Save these into {RAW_DIR} and re-run:",
              file=sys.stderr)
        for url, error in failures.items():
            name = csv_path(RAW_DIR, url).with_suffix(".zip").name
            print(f"  {url}\n    save as {name}  ({error})", file=sys.stderr)
        sys.exit(1)
    counts = load(RAW_DIR, DB_PATH)
    counts["total"] = sum(counts.values())
    width = max(map(len, counts))
    for name, rows in counts.items():
        print(f"{name:<{width}}  {rows:>12,}")
    record("row_counts", counts)


if __name__ == "__main__":
    main()
