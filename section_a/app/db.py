"""SQLite access + time helpers shared by the MCP servers."""
from __future__ import annotations

import os
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
ROOT = Path(__file__).resolve().parent.parent


def db_path() -> str:
    return os.environ.get("DATA_DB") or str(ROOT / "data" / "saathi.db")


def docs_dir() -> str:
    return os.environ.get("DOCS_DIR") or str(ROOT / "data" / "kb")


def connect() -> sqlite3.Connection:
    path = db_path()
    if not Path(path).exists():
        raise FileNotFoundError(f"DATA_DB not found: {path}")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def rows(sql: str, args: tuple = ()) -> list[dict]:
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def parse_ts(value: str | None) -> datetime | None:
    """Parse ISO 8601; naive values are taken as IST. Date-only values -> end of that day IST."""
    if value in (None, ""):
        return None
    s = str(value).strip().replace("Z", "+00:00")
    if len(s) == 10:  # YYYY-MM-DD
        d = date.fromisoformat(s)
        return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=IST)
    d = datetime.fromisoformat(s.replace(" ", "T"))
    return d if d.tzinfo else d.replace(tzinfo=IST)


def as_of_or_now(as_of: str | None) -> datetime:
    return parse_ts(as_of) or datetime.now(IST)


def norm_id(value: str | None) -> str | None:
    return None if value is None else str(value).strip().upper()
