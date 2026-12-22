from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import episode_ledger as ledger
import episode_scorecard

ET = ZoneInfo("America/New_York")
DATE = dt.date(2026, 12, 4)


def minute(hour: int, minute_: int, close: float, *, high: float | None = None, low: float | None = None):
    return {
        "time": dt.datetime(2026, 12, 4, hour, minute_, tzinfo=ET),
        "close": close,
        "high": close if high is None else high,
        "low": close if low is None else low,
        "volume": 100,
    }


def card(state: str = "bull_activated") -> dict:
    return {
        "checked_at": "2026-12-04T10:00:00-05:00",
        "state": state,
        "spot": 100.0,
        "reason": "test confirmation",
        "evidence": ["two closes", "cross-market confirmation"],
        "targets": [102.0, 104.0],
        "invalidation": 99.0,
        "bull_gate": 100.5,
        "gap_target": 102.0,
        "upper_target": 104.0,
        "downside_intermediate": 98.0,
    }


def test_repeated_semantic_card_is_one_episode(tmp_path: Path):
    db = tmp_path / "ledger.db"
    rows = [minute(10, 0, 100.0)]

    first = ledger.record_and_settle(db, card(), rows, rows[-1]["time"])
    changed_spot = card()
    changed_spot["checked_at"] = "2026-12-04T10:05:00-05:00"
    changed_spot["spot"] = 100.25
    second = ledger.record_and_settle(db, changed_spot, rows, rows[-1]["time"])

    assert first["inserted"] is True
    assert second["inserted"] is False
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM signal_episodes").fetchone()[0] == 1


def test_distinct_state_creates_distinct_episode(tmp_path: Path):
    db = tmp_path / "ledger.db"
    rows = [minute(10, 0, 100.0)]
    ledger.record_and_settle(db, card(), rows, rows[-1]["time"])
    completed = card("bull_completed_no_chase")
    completed["reason"] = "target already reached"
    ledger.record_and_settle(db, completed, rows, rows[-1]["time"])

    with sqlite3.connect(db) as con:
        states = {row[0] for row in con.execute("SELECT state FROM signal_episodes")}
    assert states == {"bull_activated", "bull_completed_no_chase"}


def test_bull_episode_settles_horizons_and_path(tmp_path: Path):
    db = tmp_path / "ledger.db"
    rows = [
        minute(10, 0, 100.0),
        minute(10, 15, 101.0, high=101.2, low=99.5),
        minute(10, 30, 102.1, high=102.2, low=101.0),
        minute(11, 0, 103.0, high=103.2, low=102.8),
        minute(15, 59, 104.0, high=104.2, low=103.8),
    ]
    result = ledger.record_and_settle(db, card(), rows, dt.datetime(2026, 12, 4, 16, 1, tzinfo=ET))

    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        outcome = con.execute("SELECT * FROM episode_outcomes WHERE episode_id=?", (result["episode_id"],)).fetchone()
    assert round(outcome["return_15m_pct"], 4) == 1.0
    assert round(outcome["return_60m_pct"], 4) == 3.0
    assert round(outcome["return_eod_pct"], 4) == 4.0
    assert outcome["target_hit"] == 1
    assert outcome["invalidation_hit"] == 0
    assert outcome["first_hit"] == "target"
    assert outcome["status"] == "settled"


def test_bear_episode_uses_directional_returns_and_first_hit(tmp_path: Path):
    db = tmp_path / "ledger.db"
    bear = card("bear_activated")
    bear["targets"] = [98.0, 96.0]
    bear["invalidation"] = 101.0
    rows = [
        minute(10, 0, 100.0),
        minute(10, 10, 99.5, high=101.2, low=99.4),
        minute(10, 15, 99.0, high=99.6, low=98.8),
        minute(10, 30, 97.8, high=99.1, low=97.7),
        minute(11, 0, 97.0, high=97.9, low=96.8),
    ]
    result = ledger.record_and_settle(db, bear, rows, dt.datetime(2026, 12, 4, 11, 0, tzinfo=ET))

    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        outcome = con.execute("SELECT * FROM episode_outcomes WHERE episode_id=?", (result["episode_id"],)).fetchone()
    assert round(outcome["return_15m_pct"], 4) == -1.0
    assert round(outcome["directional_return_15m_pct"], 4) == 1.0
    assert outcome["target_hit"] == 1
    assert outcome["invalidation_hit"] == 1
    assert outcome["first_hit"] == "invalidation"
    assert outcome["status"] == "tracking"


def test_no_chase_selects_next_favorable_target(tmp_path: Path):
    db = tmp_path / "ledger.db"
    no_chase = card("bear_completed_no_chase")
    no_chase["spot"] = 97.0
    no_chase["targets"] = [98.0, 96.0]
    no_chase["invalidation"] = 101.0
    rows = [minute(10, 0, 97.0)]

    result = ledger.record_and_settle(db, no_chase, rows, rows[-1]["time"])
    with sqlite3.connect(db) as con:
        target = con.execute(
            "SELECT target_price FROM signal_episodes WHERE episode_id=?", (result["episode_id"],)
        ).fetchone()[0]
    # Outcome-first (2026-12-22): graded target is 1R from the card's own
    # invalidation (97.0 - 4.0 = 93.0), NOT the next structural level (96.0).
    # The no-chase card's targets[1] stays stretch context only.
    assert target == 93.0


def test_scorecard_reports_directional_results_by_state(tmp_path: Path):
    db = tmp_path / "ledger.db"
    rows = [
        minute(10, 0, 100.0),
        minute(10, 15, 101.0, high=101.2, low=99.8),
        minute(11, 0, 102.0, high=102.2, low=100.9),
        minute(15, 59, 103.0, high=103.2, low=102.8),
    ]
    ledger.record_and_settle(db, card(), rows, dt.datetime(2026, 12, 4, 16, 1, tzinfo=ET))

    scorecard = episode_scorecard.build_scorecard(db)

    assert scorecard["episodes"] == 1
    assert scorecard["settled"] == 1
    assert scorecard["directional_positive_15m_rate_pct"] == 100.0
    assert scorecard["target_first"] == 1
    assert scorecard["by_state"][0]["state"] == "bull_activated"
