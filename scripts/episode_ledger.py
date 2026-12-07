#!/usr/bin/env python3
"""Append-only trade-card episodes with deterministic market outcome settlement.

The ledger records what the monitor knew at observation time. Later invocations
settle returns and price-path outcomes from the same SPY minute bars. It never
changes signal rules and never connects to a broker.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_episodes (
    episode_id INTEGER PRIMARY KEY,
    session_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup_type TEXT NOT NULL,
    state TEXT NOT NULL,
    direction TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    source_at TEXT,
    source_age_seconds REAL,
    reference_price REAL NOT NULL,
    target_price REAL,
    invalidation_price REAL,
    reason TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    context_json TEXT NOT NULL,
    semantic_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(session_date, symbol, setup_type, semantic_hash)
);

CREATE TABLE IF NOT EXISTS episode_outcomes (
    episode_id INTEGER PRIMARY KEY,
    as_of TEXT NOT NULL,
    return_15m_pct REAL,
    return_60m_pct REAL,
    return_eod_pct REAL,
    directional_return_15m_pct REAL,
    directional_return_60m_pct REAL,
    directional_return_eod_pct REAL,
    mfe_pct REAL,
    mae_pct REAL,
    target_hit INTEGER NOT NULL DEFAULT 0,
    invalidation_hit INTEGER NOT NULL DEFAULT 0,
    first_hit TEXT,
    target_hit_at TEXT,
    invalidation_hit_at TEXT,
    status TEXT NOT NULL DEFAULT 'tracking',
    settled_at TEXT,
    FOREIGN KEY (episode_id) REFERENCES signal_episodes(episode_id)
);

CREATE TABLE IF NOT EXISTS episode_operator_actions (
    action_id INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL,
    action_at TEXT NOT NULL,
    action TEXT NOT NULL,
    contract_symbol TEXT,
    entry_price REAL,
    exit_price REAL,
    realized_pnl REAL,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (episode_id) REFERENCES signal_episodes(episode_id)
);

CREATE INDEX IF NOT EXISTS idx_signal_episodes_session
ON signal_episodes(session_date, symbol, observed_at);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def _iso(value: dt.datetime) -> str:
    return value.isoformat()


def _parse(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _direction(state: str) -> str:
    if state.startswith("bull_"):
        return "bull"
    if state.startswith("bear_"):
        return "bear"
    return "neutral"


def _semantic_payload(card: dict[str, Any]) -> dict[str, Any]:
    """Keep semantic facts, excluding changing spot/VWAP/timestamps."""
    return {
        "state": card.get("state"),
        "reason": card.get("reason"),
        "evidence": card.get("evidence"),
        "targets": card.get("targets"),
        "bull_gate": card.get("bull_gate"),
        "gap_target": card.get("gap_target"),
        "upper_target": card.get("upper_target"),
        "downside_intermediate": card.get("downside_intermediate"),
    }


def semantic_hash(card: dict[str, Any]) -> str:
    encoded = json.dumps(_semantic_payload(card), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _favorable_target(card: dict[str, Any], direction: str, reference: float) -> float | None:
    candidates = [float(value) for value in card.get("targets") or [] if isinstance(value, (int, float))]
    if direction == "bull":
        favorable = [value for value in candidates if value > reference]
        return min(favorable, default=None)
    if direction == "bear":
        favorable = [value for value in candidates if value < reference]
        return max(favorable, default=None)
    return None


def record_episode(
    con: sqlite3.Connection,
    card: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    symbol: str = "SPY",
    setup_type: str = "trade_card_activation",
) -> tuple[int, bool]:
    observed = _parse(str(card["checked_at"]))
    reference = card.get("spot")
    if isinstance(reference, bool) or not isinstance(reference, (int, float)):
        raise ValueError("episode reference spot must be numeric")
    direction = _direction(str(card.get("state", "unknown")))
    source_at = max((row["time"] for row in rows if row.get("time") is not None), default=None)
    source_age = max(0.0, (observed - source_at).total_seconds()) if source_at else None
    target = _favorable_target(card, direction, float(reference))
    invalidation = card.get("invalidation")
    if isinstance(invalidation, bool) or not isinstance(invalidation, (int, float)):
        invalidation = None
    context = dict(card)
    fingerprint = semantic_hash(card)
    before = con.total_changes
    con.execute(
        """
        INSERT OR IGNORE INTO signal_episodes (
            session_date, symbol, setup_type, state, direction, observed_at,
            source_at, source_age_seconds, reference_price, target_price,
            invalidation_price, reason, evidence_json, context_json, semantic_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            observed.date().isoformat(), symbol, setup_type, card.get("state", "unknown"),
            direction, _iso(observed), _iso(source_at) if source_at else None, source_age,
            float(reference), target, float(invalidation) if invalidation is not None else None,
            str(card.get("reason", "")), json.dumps(card.get("evidence"), sort_keys=True),
            json.dumps(context, sort_keys=True), fingerprint,
        ),
    )
    inserted = con.total_changes > before
    row = con.execute(
        """SELECT episode_id FROM signal_episodes
           WHERE session_date=? AND symbol=? AND setup_type=? AND semantic_hash=?""",
        (observed.date().isoformat(), symbol, setup_type, fingerprint),
    ).fetchone()
    if row is None:
        raise RuntimeError("episode insert could not be read back")
    return int(row["episode_id"]), inserted


def _regular_rows(rows: Iterable[dict[str, Any]], session_date: dt.date) -> list[dict[str, Any]]:
    return sorted(
        (
            row for row in rows
            if row.get("time") is not None
            and row["time"].date() == session_date
            and dt.time(9, 30) <= row["time"].time() <= dt.time(16, 0)
        ),
        key=lambda row: row["time"],
    )


def _close_at(rows: list[dict[str, Any]], horizon: dt.datetime) -> float | None:
    if not rows or rows[-1]["time"] < horizon:
        return None
    eligible = [row for row in rows if row["time"] <= horizon]
    return float(eligible[-1]["close"]) if eligible else None


def _pct(close: float | None, reference: float) -> float | None:
    return None if close is None else (close / reference - 1.0) * 100.0


def _directional(value: float | None, direction: str) -> float | None:
    if value is None or direction == "neutral":
        return None
    return value if direction == "bull" else -value


def _first_hit(
    rows: list[dict[str, Any]], direction: str, target: float | None, invalidation: float | None,
) -> tuple[dt.datetime | None, dt.datetime | None]:
    target_at = invalidation_at = None
    for row in rows:
        if target_at is None and target is not None:
            target_hit = row["high"] >= target if direction == "bull" else row["low"] <= target
            if target_hit:
                target_at = row["time"]
        if invalidation_at is None and invalidation is not None:
            invalid_hit = row["low"] <= invalidation if direction == "bull" else row["high"] >= invalidation
            if invalid_hit:
                invalidation_at = row["time"]
    return target_at, invalidation_at


def settle_session(
    con: sqlite3.Connection,
    session_date: dt.date,
    rows: list[dict[str, Any]],
    now: dt.datetime,
    *,
    symbol: str = "SPY",
) -> int:
    market_rows = _regular_rows(rows, session_date)
    if not market_rows:
        return 0
    episodes = con.execute(
        "SELECT * FROM signal_episodes WHERE session_date=? AND symbol=?",
        (session_date.isoformat(), symbol),
    ).fetchall()
    updated = 0
    for episode in episodes:
        observed = _parse(episode["observed_at"])
        future = [row for row in market_rows if row["time"] >= observed]
        if not future:
            continue
        reference = float(episode["reference_price"])
        direction = str(episode["direction"])
        raw_15 = _pct(_close_at(future, observed + dt.timedelta(minutes=15)), reference)
        raw_60 = _pct(_close_at(future, observed + dt.timedelta(minutes=60)), reference)
        eod_ready = now.time() >= dt.time(16, 0) or market_rows[-1]["time"].time() >= dt.time(15, 59)
        raw_eod = _pct(float(future[-1]["close"]), reference) if eod_ready else None
        highest = max(float(row["high"]) for row in future)
        lowest = min(float(row["low"]) for row in future)
        if direction == "bull":
            mfe, mae = (highest / reference - 1) * 100, (lowest / reference - 1) * 100
        elif direction == "bear":
            mfe = (reference - lowest) / reference * 100
            mae = (reference - highest) / reference * 100
        else:
            mfe = mae = None
        target_at, invalidation_at = _first_hit(
            future, direction, episode["target_price"], episode["invalidation_price"]
        ) if direction != "neutral" else (None, None)
        first_hit = None
        if target_at or invalidation_at:
            first_hit = "target" if target_at and (not invalidation_at or target_at < invalidation_at) else "invalidation"
            if target_at and invalidation_at and target_at == invalidation_at:
                first_hit = "ambiguous_same_bar"
        con.execute(
            """
            INSERT INTO episode_outcomes (
                episode_id, as_of, return_15m_pct, return_60m_pct, return_eod_pct,
                directional_return_15m_pct, directional_return_60m_pct,
                directional_return_eod_pct, mfe_pct, mae_pct, target_hit,
                invalidation_hit, first_hit, target_hit_at, invalidation_hit_at,
                status, settled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET
                as_of=excluded.as_of, return_15m_pct=excluded.return_15m_pct,
                return_60m_pct=excluded.return_60m_pct, return_eod_pct=excluded.return_eod_pct,
                directional_return_15m_pct=excluded.directional_return_15m_pct,
                directional_return_60m_pct=excluded.directional_return_60m_pct,
                directional_return_eod_pct=excluded.directional_return_eod_pct,
                mfe_pct=excluded.mfe_pct, mae_pct=excluded.mae_pct,
                target_hit=excluded.target_hit, invalidation_hit=excluded.invalidation_hit,
                first_hit=excluded.first_hit, target_hit_at=excluded.target_hit_at,
                invalidation_hit_at=excluded.invalidation_hit_at,
                status=excluded.status, settled_at=excluded.settled_at
            """,
            (
                episode["episode_id"], _iso(now), raw_15, raw_60, raw_eod,
                _directional(raw_15, direction), _directional(raw_60, direction),
                _directional(raw_eod, direction), mfe, mae, int(target_at is not None),
                int(invalidation_at is not None), first_hit, _iso(target_at) if target_at else None,
                _iso(invalidation_at) if invalidation_at else None,
                "settled" if eod_ready else "tracking", _iso(now) if eod_ready else None,
            ),
        )
        updated += 1
    return updated


def record_and_settle(
    db_path: str | Path,
    card: dict[str, Any],
    rows: list[dict[str, Any]],
    now: dt.datetime,
    *,
    symbol: str = "SPY",
    setup_type: str = "trade_card_activation",
) -> dict[str, Any]:
    with connect(db_path) as con:
        episode_id, inserted = record_episode(
            con, card, rows, symbol=symbol, setup_type=setup_type
        )
        updated = settle_session(con, now.date(), rows, now, symbol=symbol)
    return {"episode_id": episode_id, "inserted": inserted, "outcomes_updated": updated}
