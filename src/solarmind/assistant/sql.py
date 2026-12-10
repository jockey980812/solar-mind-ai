"""Read-only SQL access for the assistant.

Claude writes its own SQL, so the database must be protected from anything that is not a
read, whatever the query text says. Three independent layers:

1. The connection is opened read-only (`mode=ro`), so SQLite itself refuses writes.
2. An authorizer callback allows only SELECT, reading columns and calling functions:
   INSERT/UPDATE/DELETE, DDL, PRAGMA, ATTACH and transactions are denied before they run.
3. sqlite3 executes one statement per call, so "SELECT 1; DROP TABLE x" is rejected.

Results are capped (rows and wall-clock time) so one careless query can't flood the
model's context or hang the app.
"""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from solarmind.config import DB_PATH

MAX_ROWS = 200
TIMEOUT_S = 15.0
MAX_CHARS = 30_000

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):  # WITH RECURSIVE
    _ALLOWED.add(sqlite3.SQLITE_RECURSIVE)


class QueryError(Exception):
    """A query that was refused or failed; the message is safe to show to the model."""


def _authorizer(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def connect_readonly(path: Path = DB_PATH) -> sqlite3.Connection:
    if not Path(path).exists():
        raise QueryError(f"Database not found at {path}. Run `python -m solarmind.data.build` first.")
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    conn.set_authorizer(_authorizer)
    return conn


def run_query(sql: str, path: Path = DB_PATH, max_rows: int = MAX_ROWS, timeout_s: float = TIMEOUT_S) -> dict:
    """Run one read-only statement. Returns {columns, rows, row_count, truncated}."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise QueryError("Empty query.")
    deadline = time.monotonic() + timeout_s
    with closing(connect_readonly(path)) as conn:
        # Called every N SQLite VM steps; returning non-zero aborts the query.
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cur = conn.execute(sql)
            rows = cur.fetchmany(max_rows + 1)
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if "interrupted" in msg:
                msg = f"Query took longer than {timeout_s:.0f} s; aggregate more or filter by date."
            elif "not authorized" in msg:
                msg = "Only read-only SELECT queries are allowed."
            raise QueryError(msg) from None
        except (sqlite3.ProgrammingError, sqlite3.Warning) as e:  # e.g. more than one statement
            raise QueryError(str(e)) from None
        columns = [d[0] for d in cur.description or []]

    truncated = len(rows) > max_rows
    rows = [[round(v, 4) if isinstance(v, float) else v for v in r] for r in rows[:max_rows]]
    return {"columns": columns, "rows": rows, "row_count": len(rows), "truncated": truncated}


def format_result(result: dict) -> str:
    """Compact JSON for the model; trims rows if the text would be too long."""
    out = dict(result)
    text = json.dumps(out, default=str)
    while len(text) > MAX_CHARS and out["rows"]:
        out["rows"] = out["rows"][: len(out["rows"]) // 2]
        out["row_count"] = len(out["rows"])
        out["truncated"] = True
        text = json.dumps(out, default=str)
    if out["truncated"]:
        out["note"] = (f"Only the first {out['row_count']} rows are shown. Aggregate in SQL "
                       "(GROUP BY, SUM, AVG) instead of reading raw rows.")
        text = json.dumps(out, default=str)
    return text


def schema_ddl(path: Path = DB_PATH) -> str:
    """The live database schema, including the explanatory comments in each CREATE statement.

    SQLite stores the original CREATE text, comments included, so this is always in step
    with the actual database (tables added by later phases appear automatically).
    """
    with closing(connect_readonly(path)) as conn:
        conn.set_authorizer(None)  # reading sqlite_master is a read, but keep it simple
        rows = conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, name"
        ).fetchall()
    return "\n\n".join(f"{sql.strip()};" for _, _, sql in rows if sql)
