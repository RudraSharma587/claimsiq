"""SQL guard: the security boundary for model-written SQL.

validate() parses with sqlglot, checks the tree, and returns SQL regenerated
from that same tree, so what runs is exactly what was checked.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

ALLOWED_TABLES = frozenset({
    "beneficiary_summary", "inpatient_claims", "outpatient_claims",
    "carrier_claims", "prescription_drug_events",
})
MAX_ROWS = 1000
MAX_SQL_CHARS = 4000
FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop,
    exp.Alter, exp.Copy, exp.Attach, exp.Detach, exp.Install, exp.Command,
    exp.Pragma, exp.Set, exp.Use, exp.Into, exp.Transaction, exp.Commit,
    exp.Rollback, exp.LoadData,
)
DENIED_FUNCTIONS = frozenset({
    "query", "query_table", "glob", "sniff_csv", "current_setting",
    "getvariable", "getenv",
})
DENIED_PREFIXES = (
    "read_", "duckdb_", "pragma_", "parquet_", "sqlite_", "postgres_",
    "mysql_", "iceberg_", "delta_",
)


class GuardError(ValueError):
    """The SQL is not a single read-only query over the allowed tables."""


def validate(sql: str) -> str:
    if len(sql) > MAX_SQL_CHARS:
        raise GuardError(f"query is longer than {MAX_SQL_CHARS} characters")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except (SqlglotError, RecursionError) as error:
        raise GuardError(f"could not parse SQL: {error}") from None
    if len(statements) != 1:
        raise GuardError(f"expected exactly one statement, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise GuardError(f"only SELECT queries are allowed, got {tree.key.upper()}")
    ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise GuardError(f"{node.key.upper()} is not allowed")
        if isinstance(node, exp.Table):
            check_table(node, ctes)
        elif isinstance(node, exp.Func):
            check_function(node)
    return cap_limit(tree).sql(dialect="duckdb", comments=False)


def check_table(table: exp.Table, ctes: set[str]) -> None:
    if not isinstance(table.this, exp.Identifier):
        raise GuardError("table functions are not allowed")
    if table.args.get("db") or table.args.get("catalog"):
        raise GuardError(f"qualified table names are not allowed: {table.sql()}")
    if table.name.lower() not in ALLOWED_TABLES | ctes:
        raise GuardError(f"table {table.name!r} is not allowed")


def check_function(function: exp.Func) -> None:
    if isinstance(function, exp.Anonymous):
        name = function.name.lower()
    else:
        name = function.sql_name().lower()
    if name in DENIED_FUNCTIONS or name.startswith(DENIED_PREFIXES):
        raise GuardError(f"function {name}() is not allowed")


def cap_limit(tree: exp.Query) -> exp.Query:
    limit = tree.args.get("limit")
    value = limit.args.get("expression") if limit else None
    if (
        isinstance(value, exp.Literal)
        and value.is_int
        and int(value.this) <= MAX_ROWS
        and not limit.args.get("limit_options")
    ):
        return tree
    return tree.limit(MAX_ROWS)
