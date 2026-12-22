"""v1.1 hardening tests (NEW file — existing tests untouched, skill §3).

Covers: contract stamp honesty (new=1R.v1, legacy stays NULL), R-ladder
first-hits incl. 1.0R rung == promoted grade, degenerate-risk flag
(ep82-style tiny risk flagged, normal risk not), scorecard additive keys.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import episode_ledger as ledger
import episode_scorecard

ET = ZoneInfo("America/New_York")


def minute(hour, minute_, close, *, high=None, low=None):
    return {
        "time": dt.datetime(2026, 12, 4, hour, minute_, tzinfo=ET),
        "close": close,
        "high": close if high is None else high,
        "low": close if low is None else low,
        "volume": 100,
    }


def bull_card(spot=100.0, invalidation=99.0):
    return {
        "checked_at": "2026-12-04T10:00:00-05:00",
        "state": "bull_activated",
        "spot": spot,
        "reason": "test confirmation",
        "evidence": ["two closes"],
        "targets": [spot + abs(spot - invalidation), spot + 5],
        "invalidation": invalidation,
        "bull_gate": spot,
        "gap_target": spot + 5,
        "upper_target": spot + 6,
        "downside_intermediate": spot - 5,
    }


def bull_rows():
    # 6+ completed 5m bars before 10:00, each 2.0pt range (typical=2.0).
    rows = []
    t = dt.datetime(2026, 12, 4, 9, 30, tzinfo=ET)
    for i in range(6):
        start = t + dt.timedelta(minutes=5 * i)
        for m in range(5):
            rows.append({
                "time": start + dt.timedelta(minutes=m),
                "close": 100.0, "high": 101.0, "low": 99.0, "volume": 100,
            })
    rows += [
        minute(10, 0, 100.0),
        minute(10, 5, 100.6, high=100.7, low=99.8),   # crosses 0.5R (100.5)
        minute(10, 10, 101.2, high=101.3, low=100.5),  # crosses 1R (101.0)
        minute(11, 0, 100.8, high=101.0, low=99.5),
        minute(15, 59, 101.0, high=101.1, low=100.9),
    ]
    return rows


def test_new_record_stamped_and_ladder_10r_matches_grade(tmp_path: Path):
    db = tmp_path / "h.db"
    rows = bull_rows()
    result = ledger.record_and_settle(db, bull_card(), rows, dt.datetime(2026, 12, 4, 16, 1, tzinfo=ET))
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        ep = con.execute("SELECT * FROM signal_episodes WHERE episode_id=?", (result["episode_id"],)).fetchone()
        out = con.execute("SELECT * FROM episode_outcomes WHERE episode_id=?", (result["episode_id"],)).fetchone()
    assert ep["outcome_contract"] == "1R.v1"
    ladder = json.loads(ep["ladder_json"])
    assert set(ladder) == {"0.5", "1.0", "1.5", "2.0"}
    assert ladder["1.0"]["first_hit"] == out["first_hit"] == "target"
    assert ep["risk_degenerate"] == 0  # risk 1.0 vs 0.25*2.0=0.5 -> not degenerate


def test_tiny_risk_flagged_but_still_graded(tmp_path: Path):
    db = tmp_path / "h2.db"
    rows = bull_rows()
    # risk 0.06pt (ep82-style) vs typical 2.0 -> degenerate, grade unaffected.
    ledger.record_and_settle(db, bull_card(spot=100.0, invalidation=99.94), rows,
                             dt.datetime(2026, 12, 4, 16, 1, tzinfo=ET))
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        ep = con.execute("SELECT * FROM signal_episodes").fetchone()
        out = con.execute("SELECT * FROM episode_outcomes").fetchone()
    assert ep["risk_degenerate"] == 1
    assert out["first_hit"] is not None  # flag never suppresses grading


def test_legacy_rows_stay_unstamped_after_migration(tmp_path: Path):
    # Simulate pre-hardening DB: create without new columns, connect() migrates.
    db = tmp_path / "legacy.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE signal_episodes (
            episode_id INTEGER PRIMARY KEY, session_date TEXT NOT NULL, symbol TEXT NOT NULL,
            setup_type TEXT NOT NULL, state TEXT NOT NULL, direction TEXT NOT NULL,
            observed_at TEXT NOT NULL, source_at TEXT, source_age_seconds REAL,
            reference_price REAL NOT NULL, target_price REAL, invalidation_price REAL,
            reason TEXT NOT NULL, evidence_json TEXT NOT NULL, context_json TEXT NOT NULL,
            semantic_hash TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(session_date, symbol, setup_type, semantic_hash));
        INSERT INTO signal_episodes (session_date, symbol, setup_type, state, direction,
            observed_at, reference_price, target_price, invalidation_price, reason,
            evidence_json, context_json, semantic_hash)
        VALUES ('2026-12-04','SPY','trade_card_activation','bull_activated','bull',
            '2026-12-04T10:00:00-05:00', 100.0, 101.0, 99.0, 'old', '[]', '{}', 'x');
    """)
    con.commit(); con.close()
    with ledger.connect(db) as con2:
        row = con2.execute("SELECT outcome_contract, ladder_json, risk_degenerate FROM signal_episodes").fetchone()
    assert row["outcome_contract"] is None
    assert row["ladder_json"] is None
    assert row["risk_degenerate"] is None


def test_scorecard_reports_hardening_keys(tmp_path: Path):
    db = tmp_path / "h3.db"
    rows = bull_rows()
    ledger.record_and_settle(db, bull_card(), rows, dt.datetime(2026, 12, 4, 16, 1, tzinfo=ET))
    card = episode_scorecard.build_scorecard(db)
    assert card["outcome_contracts"] == {"1R.v1": 1}
    assert card["r_ladder_first_hits"]["1.0"] == {"target": 1}
    assert card["degenerate_risk_episodes"] == []
    # Additive only: pre-existing keys still present.
    assert card["schema"] == "sharpedge.episode_scorecard.v1"
    assert card["target_first"] == 1
