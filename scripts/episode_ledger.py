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

from outcome_first_targets import OUTCOME_CONTRACT_ID, R_LADDER
from outcome_first_targets import is_degenerate_risk as _is_degenerate_risk
from outcome_first_targets import ladder_targets as _ladder_targets
from outcome_first_targets import primary_target as _outcome_primary_target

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
    outcome_contract TEXT,
    ladder_json TEXT,
    risk_degenerate INTEGER,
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
    _migrate_hardening_columns(con)
    return con


# v1.1 hardening (2026-12-22): additive columns only. Pre-existing rows keep
# NULLs — they were recorded before the contract stamp existed and must
# never be retro-stamped as "1R.v1". Existing columns/grades untouched.
_HARDENING_COLUMNS = (
    ("signal_episodes", "outcome_contract", "TEXT"),
    ("signal_episodes", "ladder_json", "TEXT"),
    ("signal_episodes", "risk_degenerate", "INTEGER"),
)


def _migrate_hardening_columns(con: sqlite3.Connection) -> None:
    for table, column, decl in _HARDENING_COLUMNS:
        have = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
        if column not in have:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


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
    """Outcome-first graded target (2026-12-22): entry +/- 1R from the card's
    own invalidation, fixed at record time — NOT the nearest structural level.

    The monitor already publishes targets[0] as this primary; recomputing here
    from (reference, invalidation) keeps the grade honest even if a card was
    built by older code or a producer reorders its list. Structural levels in
    card["targets"] remain stretch context and never grade the episode.
    Fail-honest: no usable invalidation/risk -> None (no target race graded).
    """
    invalidation = card.get("invalidation")
    return _outcome_primary_target(direction, reference, invalidation)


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
            invalidation_price, outcome_contract, reason, evidence_json, context_json, semantic_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            observed.date().isoformat(), symbol, setup_type, card.get("state", "unknown"),
            direction, _iso(observed), _iso(source_at) if source_at else None, source_age,
            float(reference), target, float(invalidation) if invalidation is not None else None,
            OUTCOME_CONTRACT_ID,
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
    # Grading rows are regular-session bars only: 09:30 <= start < 16:00.
    # The 15:59 bar's close IS the regular close. The 16:00 bar (present in
    # includePrePost feeds, and in some regular feeds) carries the first
    # extended-hours print and must never grade EOD or races (R3b, 2026-12-11).
    return sorted(
        (
            row for row in rows
            if row.get("time") is not None
            and row["time"].date() == session_date
            and dt.time(9, 30) <= row["time"].time() < dt.time(16, 0)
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


def _median_5m_range_before(market_rows: list[dict[str, Any]], observed: dt.datetime) -> float | None:
    """Median completed-5m range of the session so far (hardening brief rule).

    UNKNOWN (None) with fewer than 6 completed 5m bars before observation.
    Only bars fully completed at/before `observed` count — activation-
    evaluated 5m closes in the monitor use the same completed-bar rule.
    """
    import statistics

    buckets: dict[dt.datetime, list[dict[str, Any]]] = {}
    for row in market_rows:
        if row["time"] >= observed:
            continue
        stamp = row["time"].replace(minute=(row["time"].minute // 5) * 5, second=0, microsecond=0)
        buckets.setdefault(stamp, []).append(row)
    ranges = []
    for stamp, group in sorted(buckets.items()):
        if stamp + dt.timedelta(minutes=5) > observed:
            continue
        ranges.append(max(float(r["high"]) for r in group) - min(float(r["low"]) for r in group))
    if len(ranges) < 6:
        return None
    return float(statistics.median(ranges))


def _ladder_and_flag(episode: sqlite3.Row, market_rows: list[dict[str, Any]]) -> tuple[str | None, int | None]:
    """v1.1 diagnostics from STORED (reference, invalidation) — never the grade.

    Computes ladder first-hits at the predeclared R_LADDER rungs vs the same
    stored invalidation, plus the degenerate-risk flag. Legacy rows (no
    stamp) still get diagnostics computed from their stored prices when
    possible; columns stay NULL when direction/risk is unusable. The 1.0R
    rung must agree with outcome grading for stamped rows (tested).
    """
    direction = str(episode["direction"])
    if direction not in ("bull", "bear"):
        return None, None
    reference = float(episode["reference_price"])
    invalidation = episode["invalidation_price"]
    observed = _parse(str(episode["observed_at"]))
    future = [row for row in market_rows if row["time"] >= observed]
    ladder: dict[str, Any] = {}
    for rung, price in _ladder_targets(direction, reference, invalidation).items():
        target_at, inv_at = _first_hit(future, direction, price, invalidation)
        if target_at and inv_at and target_at == inv_at:
            first = "ambiguous_same_bar"
        elif target_at and (not inv_at or target_at < inv_at):
            first = "target"
        elif inv_at:
            first = "invalidation"
        else:
            first = None
        ladder[str(rung)] = {
            "price": price,
            "first_hit": first,
            "target_hit_at": _iso(target_at) if target_at else None,
            "invalidation_hit_at": _iso(inv_at) if inv_at else None,
        }
    typical = _median_5m_range_before(market_rows, observed)
    flag = _is_degenerate_risk(reference, invalidation, typical)
    return (json.dumps(ladder, sort_keys=True) if ladder else None), (None if flag is None else int(flag))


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
        # v1.1 diagnostics (additive): ladder + degenerate flag. Written to
        # signal_episodes only; episode_outcomes grades above are untouched
        # by design — diagnostics can never feed back into a grade.
        ladder_json, risk_flag = _ladder_and_flag(episode, market_rows)
        con.execute(
            "UPDATE signal_episodes SET ladder_json=?, risk_degenerate=? WHERE episode_id=?",
            (ladder_json, risk_flag, episode["episode_id"]),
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


def _default_feed(session_date: dt.date, *, symbol: str = "SPY") -> list[dict[str, Any]]:
    """Regular-hours 1m bars for one session via the monitor's Yahoo pattern.

    ``includePrePost=false`` keeps the feed regular-session; grading rows are
    additionally boundary-filtered by ``_regular_rows`` regardless of feed.
    """
    import json as _json
    import urllib.request as _urllib
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    start = int(dt.datetime.combine(session_date, dt.time(4, 0), tzinfo=et).timestamp())
    end = int(dt.datetime.combine(session_date, dt.time(21, 0), tzinfo=et).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=1m&period1={start}&period2={end}&includePrePost=false"
    )
    request = _urllib.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with _urllib.urlopen(request, timeout=25) as response:
        payload = _json.load(response)
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        return []
    quote = ((result[0].get("indicators") or {}).get("quote") or [{}])[0]
    if not quote:
        return []  # holiday / non-session: Yahoo returns an empty quote object
    rows: list[dict[str, Any]] = []
    for stamp, high, low, close, volume in zip(
        result[0].get("timestamp") or [],
        quote["high"], quote["low"], quote["close"], quote["volume"],
    ):
        if close is None:
            continue
        rows.append({
            "time": dt.datetime.fromtimestamp(stamp, dt.UTC).astimezone(et),
            "high": float(close if high is None else high),
            "low": float(close if low is None else low),
            "close": float(close),
            "volume": float(volume or 0),
        })
    return rows


def settle_session_from_feed(
    db_path: str | Path,
    session_date: dt.date,
    *,
    symbol: str = "SPY",
    fetcher=_default_feed,
) -> int:
    """Backfill settlement for one past session (R3a).

    The live monitor only settles sessions whose rows it re-presents, which
    leaves some episodes ``tracking`` forever. This fetches the session's
    bars and re-runs the EXISTING ``settle_session`` unchanged. Idempotent
    (upsert), fail-soft inputs (no rows -> 0). Never rewrites settled rows
    beyond what a re-settle with fuller rows produces — callers use it for
    sessions the monitor no longer presents.
    """
    rows = fetcher(session_date, symbol=symbol)
    if not rows:
        return 0
    end_of_day = dt.datetime.combine(
        session_date, dt.time(16, 5), tzinfo=rows[0]["time"].tzinfo
    )
    with connect(db_path) as con:
        return settle_session(con, session_date, rows, end_of_day, symbol=symbol)
