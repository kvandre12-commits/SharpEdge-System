"""Historical layer: finalized daily bars + session derivation cache.

Boundaries (by design):
- Finalized bars (date < today, market tz) are immutable history stored in
  spy_truth.db.bars_daily. They never expire by age; they are refreshed only
  to append new sessions or when a provider revision is detected.
- Today's forming bar is PROVISIONAL: it is never served from the finalized
  store as final. Callers that need it use the live fetch (historical path
  in make_cockpit) or accept an explicitly labeled provisional tail.
- Session derivations (auction context, macro overlay, monthly levels,
  AAPL verified-window) are cached as small JSON packets keyed by
  session date + input fingerprint, published atomically (tmp + replace).
  A stale or mismatched derivation is NEVER served as current: readers
  get None and recompute (or fail-soft exactly as before).

Authority: this layer only caches *inputs and derivations*. It grants no
permission, places no orders, and alters no decision thresholds.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SCHEMA = "sharpedge.historical_layer.v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "spy_truth.db"
DERIVATION_DIR = ROOT / "outputs" / "histcache"
MAX_DERIVATION_BYTES = 1_048_576  # 1 MiB hard cap per derivation packet


def market_today(now: dt.datetime | None = None) -> dt.date:
    return (now or dt.datetime.now(ET)).astimezone(ET).date()


def _connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _bars_fingerprint(rows: list[dict[str, Any]]) -> str:
    payload = [
        [r.get("date"), r.get("open"), r.get("high"), r.get("low"), r.get("close"), r.get("volume")]
        for r in rows
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def finalized_daily_bars(
    symbol: str,
    *,
    db_path: Path = DEFAULT_DB,
    end_date: dt.date | None = None,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Finalized daily bars for ``symbol`` strictly before ``end_date``.

    Returns (rows, provenance). Rows carry the same keys the Yahoo daily
    fetcher produces (date/open/high/low/close/volume) so existing
    consumers are unaffected. Empty result => caller must live-fetch.
    """
    end = (end_date or market_today()).isoformat()
    if not db_path.exists():
        return [], {"source_kind": "db:bars_daily", "available": False, "reason": "db missing"}
    con = _connect(db_path)
    try:
        has_table = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars_daily'"
        ).fetchone()
        if not has_table:
            return [], {"source_kind": "db:bars_daily", "available": False, "reason": "bars_daily missing"}
        sql = (
            "SELECT date, open, high, low, close, volume, source, ingest_ts "
            "FROM bars_daily WHERE symbol=? AND date<? ORDER BY date ASC"
        )
        params: list[Any] = [symbol, end]
        rows = [dict(r) for r in con.execute(sql, params)]
    except sqlite3.Error as exc:
        return [], {"source_kind": "db:bars_daily", "available": False, "reason": str(exc)}
    finally:
        con.close()
    for r in rows:
        for k in ("open", "high", "low", "close", "volume"):
            if r.get(k) is not None:
                r[k] = float(r[k])
    if limit is not None and limit >= 0:
        rows = rows[-limit:] if limit else []
    provenance = {
        "source_kind": "db:bars_daily",
        "available": bool(rows),
        "symbol": symbol,
        "bar_count": len(rows),
        "first_date": rows[0]["date"] if rows else None,
        "last_date": rows[-1]["date"] if rows else None,
        "end_exclusive": end,
        "content_hash": _bars_fingerprint(rows),
        "sources": sorted({r.get("source") for r in rows if r.get("source")}),
    }
    return rows, provenance


def upsert_finalized_bars(
    symbol: str,
    rows: list[dict[str, Any]],
    *,
    db_path: Path = DEFAULT_DB,
    source: str = "yahoo_chart_1d",
    end_date: dt.date | None = None,
) -> dict[str, Any]:
    """Upsert FINALIZED bars only (date < market today). Returns a report.

    Revision detection: rows whose stored OHLCV differs from the incoming
    finalized row are counted as revised; the report carries the count so
    callers/logs can see provider restatements instead of hiding them.
    """
    end = (end_date or market_today()).isoformat()
    finalized = [r for r in rows if str(r.get("date", "")) < end]
    skipped_provisional = len(rows) - len(finalized)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS bars_daily (
                date TEXT NOT NULL, symbol TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                source TEXT, ingest_ts TEXT,
                PRIMARY KEY (symbol, date))
            """
        )
        revised = 0
        inserted = 0
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        for r in finalized:
            existing = con.execute(
                "SELECT open, high, low, close, volume FROM bars_daily WHERE symbol=? AND date=?",
                (symbol, r["date"]),
            ).fetchone()
            if existing is None:
                inserted += 1
            elif tuple(existing) != (
                float(r["open"]), float(r["high"]), float(r["low"]),
                float(r["close"]), float(r.get("volume") or 0),
            ):
                revised += 1
            con.execute(
                """
                INSERT INTO bars_daily (date, symbol, open, high, low, close, volume, source, ingest_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, volume=excluded.volume,
                    source=excluded.source, ingest_ts=excluded.ingest_ts
                """,
                (r["date"], symbol, float(r["open"]), float(r["high"]), float(r["low"]),
                 float(r["close"]), float(r.get("volume") or 0), source, now_iso),
            )
        con.commit()
    finally:
        con.close()
    return {
        "symbol": symbol,
        "finalized_rows": len(finalized),
        "inserted": inserted,
        "revised": revised,
        "skipped_provisional": skipped_provisional,
        "end_exclusive": end,
    }


def refresh_symbol_from_live(
    symbol: str,
    *,
    db_path: Path = DEFAULT_DB,
    fetcher: Callable[[str], tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
    end_date: dt.date | None = None,
) -> dict[str, Any]:
    """Fetch live daily bars, store finalized subset, return refresh report.

    ``fetcher`` injection keeps tests/network-free. Default defers import to
    cockpit.market_data_sources to avoid a hard cycle at module load.
    """
    if fetcher is None:
        from market_data_sources import fetch_yahoo_daily_bars

        fetcher = lambda s: fetch_yahoo_daily_bars(s)  # noqa: E731
    rows, source = fetcher(symbol)
    report = upsert_finalized_bars(symbol, rows, db_path=db_path, end_date=end_date)
    report["live_source"] = {
        k: source.get(k) for k in ("provider", "last_bar_utc", "bar_count", "first_date", "last_date")
    }
    return report


# ---------------------------------------------------------------------------
# Session derivation cache (atomic JSON publication)
# ---------------------------------------------------------------------------

def derivation_key(kind: str, session_date: str, input_fingerprint: str) -> str:
    raw = f"{kind}|{session_date}|{input_fingerprint}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _derivation_path(key: str, cache_dir: Path) -> Path:
    return cache_dir / f"{key}.json"


def load_derivation(
    kind: str,
    session_date: str,
    input_fingerprint: str,
    *,
    cache_dir: Path = DERIVATION_DIR,
) -> dict[str, Any] | None:
    """Return cached derivation payload, or None on ANY mismatch.

    Stale (wrong session), corrupt, oversized, or schema-mismatched entries
    are treated as misses — never served as current data.
    """
    path = _derivation_path(derivation_key(kind, session_date, input_fingerprint), cache_dir)
    try:
        if not path.exists() or path.stat().st_size > MAX_DERIVATION_BYTES:
            return None
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        envelope.get("schema") != SCHEMA
        or envelope.get("kind") != kind
        or envelope.get("session_date") != session_date
        or envelope.get("input_fingerprint") != input_fingerprint
        or not isinstance(envelope.get("payload"), dict)
    ):
        return None
    return envelope["payload"]


def store_derivation(
    kind: str,
    session_date: str,
    input_fingerprint: str,
    payload: dict[str, Any],
    *,
    cache_dir: Path = DERIVATION_DIR,
    now: dt.datetime | None = None,
) -> Path:
    """Atomically publish a derivation packet (tmp + fsync + os.replace)."""
    envelope = {
        "schema": SCHEMA,
        "kind": kind,
        "session_date": session_date,
        "input_fingerprint": input_fingerprint,
        "stored_at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(),
        "payload": payload,
    }
    encoded = json.dumps(envelope, sort_keys=True).encode("utf-8")
    if len(encoded) > MAX_DERIVATION_BYTES:
        raise ValueError(f"derivation packet too large: {len(encoded)} > {MAX_DERIVATION_BYTES}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = derivation_key(kind, session_date, input_fingerprint)
    tmp = cache_dir / f".{key}.tmp.{os.getpid()}"
    final = _derivation_path(key, cache_dir)
    with open(tmp, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, final)
    return final


def get_or_compute_derivation(
    kind: str,
    session_date: str,
    input_fingerprint: str,
    compute: Callable[[], dict[str, Any]],
    *,
    cache_dir: Path = DERIVATION_DIR,
) -> tuple[dict[str, Any], bool]:
    """Return (payload, from_cache). Compute failures propagate to caller,
    preserving each consumer's existing fail-soft handling."""
    cached = load_derivation(kind, session_date, input_fingerprint, cache_dir=cache_dir)
    if cached is not None:
        return cached, True
    payload = compute()
    try:
        store_derivation(kind, session_date, input_fingerprint, payload, cache_dir=cache_dir)
    except (OSError, ValueError):
        pass  # cache is an optimization; never break the live path for it
    return payload, False


def inputs_fingerprint(*parts: Any) -> str:
    """Stable fingerprint over derivation inputs (hashes as strings)."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


__all__ = [
    "DERIVATION_DIR",
    "MAX_DERIVATION_BYTES",
    "SCHEMA",
    "derivation_key",
    "finalized_daily_bars",
    "get_or_compute_derivation",
    "inputs_fingerprint",
    "load_derivation",
    "market_today",
    "refresh_symbol_from_live",
    "store_derivation",
    "upsert_finalized_bars",
]
