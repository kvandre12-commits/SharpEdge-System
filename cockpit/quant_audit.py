"""QUANT FORGE III — historical data provenance & coverage auditing.

Every table the factory touches gets an audit record: row/session
counts, era ranges, null rates per column, duplicate keys, gap
analysis (missing sessions vs expected trading calendar proxy =
weekdays), per-column coverage of research-critical fields (gamma,
volume), and source fingerprints (file sha256 at audit time).

The audit is the factory's first gate: a hypothesis whose required
fields fail coverage thresholds is UNTESTABLE before it runs — the
registry records that verdict with the audit numbers as evidence.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import sqlite3
from pathlib import Path


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _weekday_gaps(sessions: list[str]) -> dict:
    """Missing weekday sessions inside [first,last] (calendar proxy:
    holidays will appear as 'gaps' too -- reported, not hidden)."""
    if not sessions:
        return {"expected_weekdays": 0, "present": 0, "missing_weekdays": 0,
                "missing_sample": []}
    lo = _dt.date.fromisoformat(sessions[0])
    hi = _dt.date.fromisoformat(sessions[-1])
    expected = []
    d = lo
    while d <= hi:
        if d.weekday() < 5:
            expected.append(d.isoformat())
        d += _dt.timedelta(days=1)
    have = set(sessions)
    missing = [s for s in expected if s not in have]
    return {"expected_weekdays": len(expected), "present": len(have),
            "missing_weekdays": len(missing), "missing_sample": missing[:10]}


def audit_table(con: sqlite3.Connection, table: str, *, date_col: str,
                key_cols: list[str], coverage_cols: list[str] | None = None,
                where: str = "") -> dict:
    """Full coverage audit for one table (optionally filtered)."""
    full = f"{table} {where}".strip()
    # filter composition: parenthesize the caller's WHERE and AND our probes
    filt = f"({where[5:].strip()})" if where.upper().startswith("WHERE ") else None
    n_rows = con.execute(f"SELECT COUNT(*) FROM {full}").fetchone()[0]
    sessions = [r[0] for r in con.execute(
        f"SELECT DISTINCT {date_col} FROM {full} ORDER BY 1")]
    sessions = [str(s)[:10] for s in sessions]
    keyset = ",".join(key_cols)
    n_keys = con.execute(f"SELECT COUNT(*) FROM (SELECT DISTINCT {keyset} FROM {full})").fetchone()[0]
    null_rates = {}
    cols = [c[1] for c in con.execute(f"PRAGMA table_info({table})")]
    for c in (coverage_cols or cols):
        cond = f"{c} IS NULL" if filt is None else f"{filt} AND {c} IS NULL"
        nulls = con.execute(
            f"SELECT COUNT(*) FROM {table}" + (f" WHERE {cond}" if filt else f" WHERE {cond}")).fetchone()[0]
        zeros = 0
        if c not in ("date", "ts", "session_date", "snapshot_ts"):
            try:
                condz = f"{c} = 0" if filt is None else f"{filt} AND {c} = 0"
                zeros = con.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE {condz}").fetchone()[0]
            except sqlite3.Error:
                zeros = None
        null_rates[c] = {"nulls": nulls, "zeros": zeros,
                         "null_rate": round(nulls / max(n_rows, 1), 4)}
    return {
        "table": table, "where": where or "(all)",
        "rows": n_rows, "sessions": len(sessions),
        "era": {"first": sessions[0] if sessions else None,
                "last": sessions[-1] if sessions else None},
        "distinct_keys": n_keys,
        "duplicate_rows": n_rows - n_keys,
        "weekday_gaps": _weekday_gaps(sessions),
        "null_rates": null_rates,
    }


def audit_database(db_path: str | Path) -> dict:
    """Audit the factory's source DB. Read-only."""
    p = Path(db_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"audit target missing: {p}")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        audits = [
            audit_table(con, "bars_daily", date_col="date",
                        key_cols=["date", "symbol"],
                        coverage_cols=["open", "high", "low", "close", "volume"],
                        where="WHERE symbol='SPY'"),
            audit_table(con, "bars_daily", date_col="date",
                        key_cols=["date", "symbol"],
                        coverage_cols=["open", "high", "low", "close", "volume"],
                        where="WHERE symbol='WMT'"),
            audit_table(con, "spy_bars_15m", date_col="session_date",
                        key_cols=["ts", "symbol"],
                        coverage_cols=["open", "high", "low", "close", "volume"]),
            audit_table(con, "wmt_bars_15m", date_col="session_date",
                        key_cols=["ts", "symbol"],
                        coverage_cols=["open", "high", "low", "close", "volume"]),
            audit_table(con, "options_chain_snapshots", date_col="session_date",
                        key_cols=["snapshot_ts", "underlying", "expiry_date", "strike"],
                        coverage_cols=["call_oi", "put_oi", "call_volume", "put_volume",
                                       "call_gamma", "put_gamma"],
                        where="WHERE underlying='SPY'"),
            audit_table(con, "options_chain_snapshots", date_col="session_date",
                        key_cols=["snapshot_ts", "underlying", "expiry_date", "strike"],
                        coverage_cols=["call_oi", "put_oi", "call_volume", "put_volume",
                                       "call_gamma", "put_gamma"],
                        where="WHERE underlying='WMT'"),
        ]
        return {"source_db": str(p), "source_db_sha256": _sha256_file(p),
                "tables": {f"{a['table']}{a['where']}": a for a in audits}}
    finally:
        con.close()


def coverage_gate(audit: dict, *, required_sessions: int,
                  max_null_rate: dict[str, float] | None = None,
                  max_missing_weekday_rate: float = 0.25) -> dict:
    """Decide TESTABLE / UNTESTABLE for one audited table slice."""
    problems = []
    if audit["sessions"] < required_sessions:
        problems.append(f"sessions {audit['sessions']} < required {required_sessions}")
    gaps = audit["weekday_gaps"]
    if gaps["expected_weekdays"]:
        rate = gaps["missing_weekdays"] / gaps["expected_weekdays"]
        if rate > max_missing_weekday_rate:
            problems.append(f"missing-weekday rate {rate:.3f} > {max_missing_weekday_rate}")
    for col, maxr in (max_null_rate or {}).items():
        nr = audit["null_rates"].get(col, {}).get("null_rate", 1.0)
        if nr > maxr:
            problems.append(f"{col} null_rate {nr} > {maxr}")
    return {"testable": not problems, "problems": problems}
