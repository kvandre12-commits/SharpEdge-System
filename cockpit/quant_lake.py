"""QUANT FORGE IV — governed financial data lake over Alexandria federation.

Extends the Alexandria fabric (catalog + residency + hash-verified
materialization) with financial-data semantics:

  - **Catalog**: every dataset carries license, provenance (source,
    fetch method, fetched_at), temporal coverage (first/last session),
    schema + granularity, revision history (append-only), expected
    sha256 (verified on materialize; mismatches refuse).
  - **Point-in-time (PIT)**: datasets carry `available_from` /
    `as_of` semantics — `as_of(date)` returns only rows whose
    publication date <= date (no look-ahead from revised series).
    Revisions are kept, never overwritten.
  - **Survivorship controls**: universe membership is PIT — a symbol
    is in the universe at date t only if listed then (delisted rows
    retained, flagged `delisted`, never silently dropped).
  - **Temporal intersection gates**: `intersection_gate()` computes
    the joint coverage timeline across daily/intraday/options/econ
    datasets and renders a family TESTABLE/UNTESTABLE *before* any
    hypothesis code runs (the F3 lesson, institutionalized).
  - **Missing ≠ zero**: NULLs stay NULL end-to-end; coverage audits
    distinguish `missing` (absent row), `null` (present, NULL value),
    and `zero` (present, genuine 0.0). Strategies must handle each
    explicitly; ambiguous coercion is a hard error in loaders.
  - **Residency economics**: remote_only → cached → materialized →
    durable (Alexandria federation), with per-dataset measured costs
    (acquisition bytes/seconds, storage bytes, compute seconds) in a
    cost ledger — acquisition/storage/compute accounted separately.
  - **Consumed-holdout isolation**: datasets carry `consumed` flags;
    discovery loaders refuse consumed datasets for tuning/selection
    (QF-III firewall carried forward).

Sources: ONLY public/licensed/authorized endpoints with stated terms
(see SOURCES). No unauthorized scraping. No unapproved purchases.
Every fetch is recorded with license + terms snapshot at fetch time.

Research only. No broker. No orders. No execution authority.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from . import alexandria as ax
from .alexandria_federation import (  # noqa: F401  (re-exported for lake users)
    RESIDENCY, federation_stats, init_federation, materialize, residency_of,
)
from .sharpedge_paths import data_dir

LAKE_SCHEMA = 1
DATASET_CLASSES = ("daily_bars", "intraday_bars", "options_chain",
                   "options_open_interest", "economic_series", "reference")
MISSING = "missing"   # absent row
NULL = "null"         # present row, NULL value
ZERO = "zero"         # present row, genuine 0.0


def lake_db_path() -> Path:
    d = data_dir() / "alexandria"
    d.mkdir(parents=True, exist_ok=True)
    return d / "catalog.db"


_LAKE_SCHEMA = """
CREATE TABLE IF NOT EXISTS lake_datasets (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  category TEXT NOT NULL,             -- DATASET_CLASSES
  symbol TEXT DEFAULT '',             -- underlying/symbol or '' for macro
  source_url TEXT DEFAULT '',
  source_name TEXT DEFAULT '',
  license TEXT DEFAULT 'unknown',     -- alexandria LICENSES vocabulary
  terms_snapshot TEXT DEFAULT '',     -- access terms as of fetch
  fetch_method TEXT DEFAULT '',       -- e.g. 'fred_csv_api', 'alpaca_rest', 'local_db_extract'
  fetched_at REAL,
  granularity TEXT DEFAULT '',        -- '1d' | '15m' | 'snapshot' | 'monthly' ...
  schema_json TEXT DEFAULT '{}',      -- column -> type map
  coverage_first TEXT DEFAULT '',     -- first session (ISO date)
  coverage_last TEXT DEFAULT '',      -- last session
  expected_sha256 TEXT DEFAULT '',    -- verified on materialize
  expected_size INTEGER DEFAULT 0,
  remote_url TEXT DEFAULT '',
  residency TEXT DEFAULT 'remote_only',
  vsn_ref TEXT DEFAULT '',
  pit_available_from TEXT DEFAULT '', -- earliest date rows were public
  revisions_json TEXT DEFAULT '[]',   -- append-only revision history
  universe_note TEXT DEFAULT '',      -- survivorship/PIT notes
  consumed INTEGER DEFAULT 0,         -- 1 = holdout consumed; discovery-refused
  created_at REAL, updated_at REAL
);
CREATE TABLE IF NOT EXISTS lake_costs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_id TEXT NOT NULL,
  kind TEXT NOT NULL,                 -- acquisition | storage | compute
  measured REAL NOT NULL,             -- bytes or seconds (unit in note)
  note TEXT DEFAULT '',
  at REAL
);
CREATE TABLE IF NOT EXISTS lake_revisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_id TEXT NOT NULL,
  revision TEXT NOT NULL,             -- what changed (e.g. 'fetch 2026-12-27', 'restated 2024')
  sha256 TEXT DEFAULT '',
  note TEXT DEFAULT '',
  at REAL
);
"""


def init_lake() -> None:
    ax.init_db()
    from .alexandria_federation import init_federation as _init_fed
    _init_fed()
    conn = ax._connect()
    try:
        conn.executescript(_LAKE_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def _conn():
    init_lake()
    return ax._connect()


def register_dataset(ds: dict) -> dict:
    """Catalog a dataset (remote_only by default — bytes NOT pulled).
    License guard inherited from Alexandria: unknown license can never
    be classed usable; financial datasets require a stated license."""
    _lic = (ds.get("license") or "").strip()
    assert (_lic and _lic != "unknown") or ds.get("category") == "reference", \
        "financial dataset with unknown/empty license refused (Alexandria doctrine)"
    conn = _conn()
    try:
        cols = ["id", "title", "category", "symbol", "source_url", "source_name",
                "license", "terms_snapshot", "fetch_method", "fetched_at",
                "granularity", "schema_json", "coverage_first", "coverage_last",
                "expected_sha256", "expected_size", "remote_url", "pit_available_from",
                "universe_note", "consumed"]
        vals = [ds.get(c) for c in cols]
        now = time.time()
        conn.execute(
            f"INSERT OR REPLACE INTO lake_datasets ({','.join(cols)}, created_at, updated_at) "
            f"VALUES ({','.join('?' * len(cols))}, ?, ?)", [*vals, now, now])
        conn.execute("INSERT INTO lake_revisions (dataset_id, revision, sha256, note, at) "
                     "VALUES (?,?,?, ?,?)",
                     (ds["id"], f"register ({ds.get('fetch_method', 'catalog-only')})",
                      ds.get("expected_sha256", ""), ds.get("terms_snapshot", "")[:200], now))
        conn.commit()
        return {"id": ds["id"], "residency": "remote_only", "registered_at": now}
    finally:
        conn.close()


def record_revision(dataset_id: str, revision: str, *, sha256: str = "",
                    note: str = "") -> dict:
    conn = _conn()
    try:
        conn.execute("INSERT INTO lake_revisions (dataset_id, revision, sha256, note, at) "
                     "VALUES (?,?,?,?,?)",
                     (dataset_id, revision, sha256, note, time.time()))
        conn.commit()
        return {"dataset_id": dataset_id, "revision": revision}
    finally:
        conn.close()


def record_cost(dataset_id: str, kind: str, measured: float, note: str = "") -> None:
    assert kind in ("acquisition", "storage", "compute")
    conn = _conn()
    try:
        conn.execute("INSERT INTO lake_costs (dataset_id, kind, measured, note, at) "
                     "VALUES (?,?,?,?,?)",
                     (dataset_id, kind, float(measured), note, time.time()))
        conn.commit()
    finally:
        conn.close()


def cost_ledger(dataset_id: str | None = None) -> dict:
    conn = _conn()
    try:
        q = "SELECT dataset_id, kind, SUM(measured) FROM lake_costs"
        args = ()
        if dataset_id:
            q += " WHERE dataset_id=?"
            args = (dataset_id,)
        q += " GROUP BY dataset_id, kind"
        rows = conn.execute(q, args).fetchall()
        out: dict[str, dict[str, float]] = {}
        for did, kind, total in rows:
            out.setdefault(did, {})[kind] = total
        return out
    finally:
        conn.close()


def get_dataset(dataset_id: str) -> dict | None:
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM lake_datasets WHERE id=?",
                           (dataset_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_datasets(category: str | None = None) -> list[dict]:
    conn = _conn()
    try:
        q = "SELECT * FROM lake_datasets"
        args = ()
        if category:
            q += " WHERE category=?"
            args = (category,)
        return [dict(r) for r in conn.execute(q + " ORDER BY id", args).fetchall()]
    finally:
        conn.close()


# --------------------------------------------------- temporal intersection

def intersection_gate(specs: list[dict], *, min_sessions: int) -> dict:
    """Joint coverage across datasets. Each spec: {id, coverage_first,
    coverage_last, granularity}. Returns the overlapping session window
    [max(firsts), min(lasts)] and TESTABLE iff it spans >= min_sessions
    (weekday-count approximation -- exact session lists come from the
    materialized audits; the gate is deliberately conservative)."""
    if not specs:
        return {"testable": False, "problems": ["no datasets given"], "window": None}
    lo = max(s["coverage_first"] for s in specs)
    hi = min(s["coverage_last"] for s in specs)
    import datetime as _dt
    if lo > hi:
        return {"testable": False,
                "problems": [f"empty intersection: max(firsts)={lo} > min(lasts)={hi}"],
                "window": None, "datasets": [s["id"] for s in specs]}
    d0, d1 = _dt.date.fromisoformat(lo), _dt.date.fromisoformat(hi)
    weekdays = sum(1 for i in range((d1 - d0).days + 1)
                   if (_dt.date.fromordinal(d0.toordinal() + i)).weekday() < 5)
    ok = weekdays >= min_sessions
    return {"testable": ok,
            "problems": [] if ok else [f"intersection {weekdays} weekdays < required {min_sessions}"],
            "window": [lo, hi], "weekdays": weekdays,
            "datasets": [s["id"] for s in specs]}


# ------------------------------------------------------------- PIT access

def as_of_rows(rows: list[dict], *, as_of: str, date_key: str = "session_date",
               available_key: str | None = None) -> list[dict]:
    """Point-in-time filter: keep only rows publicly available by as_of.
    Rows carry session_date (observation) and optionally avail_from
    (publication). Without avail_from, observation date is the bound
    (conservative for same-day-known series, stated)."""
    out = []
    for r in rows:
        avail = str(r.get(available_key) or r.get(date_key) or "")[:10]
        if avail and avail <= as_of:
            out.append(r)
    return out


def classify_value(v) -> str:
    """Missing vs null vs zero -- never conflated (QF-IV requirement).

    FRED-style blank encodings ("" and ".") are NULL (present row,
    no observation -- e.g. market holidays), never a value. Numeric
    strings parse: "0"/0.0 is a genuine ZERO. (Verifier-caught:
    302 blank VIX holiday rows were counted as values in round 1.)
    """
    if v is None:
        return NULL
    if isinstance(v, str):
        s = v.strip()
        if s in ("", "."):
            return NULL
        try:
            f = float(s)
        except ValueError:
            return "value"
        return ZERO if f == 0 else "value"
    if isinstance(v, (int, float)) and v == 0:
        return ZERO
    return "value"


def coverage_profile(rows: list[dict], cols: list[str]) -> dict:
    """Per-column missing/null/zero/value counts for materialized rows."""
    prof = {}
    n = len(rows)
    for c in cols:
        counts = {MISSING: 0, NULL: 0, ZERO: 0, "value": 0}
        for r in rows:
            if c not in r:
                counts[MISSING] += 1
            else:
                counts[classify_value(r[c])] += 1
        prof[c] = {"n": n, **counts,
                   "null_rate": round(counts[NULL] / max(n, 1), 4)}
    return prof
