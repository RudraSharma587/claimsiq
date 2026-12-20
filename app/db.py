"""Read-only DuckDB access: one shared database, one cursor per query."""

import threading
from pathlib import Path
from typing import Any

import duckdb

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "claims.duckdb"
TIMEOUT_S = 10.0


class QueryTimeout(Exception):
    pass


class Database:
    """Queries are CPU-bound and DuckDB releases the GIL while executing, so
    callers run them from worker threads, each on its own cursor: no locks."""

    def __init__(self, path: Path = DB_PATH) -> None:
        self._con = duckdb.connect(
            path,
            read_only=True,
            config={"enable_external_access": False, "lock_configuration": True},
        )

    def run(
        self, sql: str, params: dict[str, Any] | None = None, timeout: float = TIMEOUT_S
    ) -> tuple[list[str], list[tuple]]:
        cursor = self._con.cursor()
        watchdog = threading.Timer(timeout, cursor.interrupt)
        watchdog.start()
        try:
            result = cursor.execute(sql, params)
            return [column[0] for column in result.description], result.fetchall()
        except duckdb.InterruptException as error:
            raise QueryTimeout(f"query exceeded {timeout:g}s") from error
        finally:
            watchdog.cancel()
            cursor.close()

    def close(self) -> None:
        self._con.close()
