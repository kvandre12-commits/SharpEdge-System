from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import episode_ledger as ledger
import episode_regrade as regrade

ET = ZoneInfo("America/New_York")
DAY = dt.date(2026, 12, 4)


def minute(hour: int, minute_: int, close: float, *, high=None, low=None):
    return {
        "time": dt.datetime(2026, 12, 4, hour, minute_, tzinfo=ET),
        "open": close,
        "close": close,
        "high": close if high is None else high,
        "low": close if low is None else low,
        "volume": 100,
    }


def episode(state="bear_activated", **overrides):
    base = {
        "episode_id": 1,
        "session_date": "2026-12-04",
        "setup_type": "trade_card_activation",
        "state": state,
        "direction": "bear" if state.startswith("bear_") else "bull",
        "observed_at": "2026-12-04T10:00:00-05:00",
        "reference_price": 100.0,
        "target_price": 98.0,
        "invalidation_price": 101.0,
    }
    base.update(overrides)
    return base


def bear_bars():
    return [
        minute(10, 0, 100.0),
        minute(10, 10, 99.5, high=100.8, low=99.4),
        minute(10, 15, 99.0, high=99.6, low=98.8),
        minute(10, 30, 97.8, high=99.1, low=97.7),
        minute(11, 0, 97.0, high=97.9, low=96.8),
        minute(15, 59, 96.5, high=97.0, low=96.2),
    ]


def test_grade_episode_matches_ledger_formulas():
    graded = regrade.grade_episode(episode(), bear_bars())
    assert graded["activation_class"] == "activated"
    assert round(graded["directional_return_15m_pct"], 4) == 1.0
    assert round(graded["directional_return_60m_pct"], 4) == 3.0
    assert round(graded["directional_return_eod_pct"], 4) == 3.5
    assert graded["first_hit"] == "target"
    assert graded["session_complete"] is True


def test_activation_classes_keep_hindsight_separate_from_go():
    assert regrade.activation_class("bear_activated") == "activated"
    assert regrade.activation_class("bull_activated") == "activated"
    assert regrade.activation_class("bull_completed_no_chase_unplanned") == "unplanned"
    assert regrade.activation_class("bear_completed_no_chase") == "completed_no_chase"
    assert regrade.activation_class("bear_fomc_post_press_acceptance") == "acceptance"
    assert regrade.activation_class("waiting") == "waiting"


def test_null_target_and_invalidation_grade_race_unavailable_not_zero():
    graded = regrade.grade_episode(
        episode(target_price=None, invalidation_price=None), bear_bars()
    )
    assert graded["first_hit"] is None
    assert graded["target_hit"] == 0 and graded["invalidation_hit"] == 0
    assert graded["race_unavailable_reason"] is not None
    # Returns/MFE still computable from bars alone.
    assert graded["directional_return_eod_pct"] is not None
    assert graded["mfe_pct"] is not None


def test_incomplete_session_marks_eod_unavailable():
    bars = bear_bars()[:-1]  # last bar 11:00, session not run to 15:59
    graded = regrade.grade_episode(episode(), bars)
    assert graded["session_complete"] is False
    assert graded["directional_return_eod_pct"] is None


def test_reconcile_distinguishes_tracking_gap_from_disagreement():
    graded = regrade.grade_episode(episode(), bear_bars())
    tracking = {
        "status": "tracking",
        "directional_return_15m_pct": graded["directional_return_15m_pct"],
        "directional_return_60m_pct": graded["directional_return_60m_pct"],
        "directional_return_eod_pct": None,  # settlement never ran EOD pass
        "mfe_pct": graded["mfe_pct"],
        "mae_pct": graded["mae_pct"],
        "target_hit": graded["target_hit"],
        "invalidation_hit": graded["invalidation_hit"],
        "first_hit": graded["first_hit"],
    }
    result = regrade.reconcile(graded, tracking)
    assert result["status"] == "missing_settlement"
    assert "directional_return_eod_pct" in result["diffs"]

    settled_wrong = dict(tracking)
    settled_wrong["status"] = "settled"
    settled_wrong["directional_return_eod_pct"] = -9.99
    assert regrade.reconcile(graded, settled_wrong)["status"] == "disagreement"

    exact = dict(tracking)
    exact["status"] = "settled"
    exact["directional_return_eod_pct"] = graded["directional_return_eod_pct"]
    assert regrade.reconcile(graded, exact)["status"] == "agree"
    assert regrade.reconcile(graded, None)["status"] == "no_stored_outcome"


def test_build_report_end_to_end_with_stub_fetcher(tmp_path: Path):
    db = tmp_path / "ledger.db"
    card = {
        "checked_at": "2026-12-04T10:00:00-05:00",
        "state": "bear_activated",
        "spot": 100.0,
        "reason": "test",
        "evidence": ["two closes"],
        "targets": [98.0, 96.0],
        "invalidation": 101.0,
        "bull_gate": 100.5,
        "gap_target": 102.0,
        "upper_target": 104.0,
        "downside_intermediate": 99.0,
    }
    bars = bear_bars()
    # Ledger settle runs mid-session with morning bars only (last row 11:00):
    # stored row stays "tracking" with no EOD return, exactly like production.
    morning = [b for b in bars if b["time"].hour < 15]
    ledger.record_and_settle(db, card, morning, dt.datetime(2026, 12, 4, 11, 0, tzinfo=ET))

    report = regrade.build_report(
        db, fetcher=lambda day, symbol="SPY": bars
    )
    assert report["episodes_graded"] == 1
    block = report["by_activation_class"]["activated"]
    assert block["episodes"] == 1
    assert block["directional_eod"]["n"] == 1
    assert block["directional_eod"]["positive"] == 1
    assert block["first_hit_target"] == 1
    # The whole point: regrade completes the settlement the ledger never ran.
    assert report["reconciliation"].get("missing_settlement", 0) >= 1

    # DB must be untouched in episode count (read-only contract).
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    assert con.execute("SELECT COUNT(*) FROM signal_episodes").fetchone()[0] == 1
    con.close()
