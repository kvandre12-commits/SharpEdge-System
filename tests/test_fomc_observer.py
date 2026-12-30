from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))

import fomc_observer as observer

ET = ZoneInfo("America/New_York")
EVENT_DATE = dt.date(2026, 12, 9)


def bar(minute: int, close: float, *, high: float | None = None, low: float | None = None):
    return (
        minute,
        close,
        close if high is None else high,
        close if low is None else low,
        close,
        100,
    )


def pre_event_rows() -> list[tuple]:
    rows = [bar(minute, 100.0, high=100.4, low=99.6) for minute in range(240, 265)]
    return rows


def at(hour: int, minute: int) -> dt.datetime:
    return dt.datetime(2026, 12, 9, hour, minute, tzinfo=ET)


def signal(session_date: str = "2026-12-09") -> dict:
    return {"source_freshness": {"price": {"session_date": session_date}}}


def test_freezes_pre_event_range_before_statement():
    packet = observer.classify(pre_event_rows(), at(13, 56))

    assert packet["state"] == "fomc_range_frozen"
    assert packet["pre_fomc_high"] == 100.4
    assert packet["pre_fomc_low"] == 99.6
    assert packet["broker_action"] == "none"


def test_initial_upside_break_is_observation_not_entry_permission():
    rows = pre_event_rows() + [bar(270, 100.9, high=101.0, low=100.0)]
    packet = observer.classify(rows, at(14, 2))

    assert packet["state"] == "bull_fomc_initial_break"
    assert "initial move only" in packet["evidence"]
    assert packet["invalidation"] == 100.4


def test_two_completed_closes_confirm_upside_acceptance():
    rows = pre_event_rows() + [
        bar(270, 100.9, high=101.0, low=100.0),
        bar(280, 100.7),
        bar(281, 100.8),
    ]
    packet = observer.classify(rows, at(14, 12))

    assert packet["state"] == "bull_fomc_acceptance"
    assert packet["targets"] == [101.2]


def test_failed_initial_upside_break_classifies_bearish_reentry():
    rows = pre_event_rows() + [
        bar(270, 100.9, high=101.0, low=100.0),
        bar(280, 100.2),
        bar(281, 100.1),
    ]
    packet = observer.classify(rows, at(14, 12))

    assert packet["state"] == "bear_fomc_failed_upside_break"
    assert packet["targets"] == [99.6]


def test_press_conference_resets_statement_read():
    rows = pre_event_rows() + [bar(270, 100.9, high=101.0, low=100.0)]
    packet = observer.classify(rows, at(14, 32))

    assert packet["state"] == "fomc_press_conference_reset"
    assert "resets" in packet["reason"]


def test_post_press_requires_two_completed_five_minute_closes():
    rows = pre_event_rows() + [
        bar(minute, 100.7, high=100.8, low=100.5) for minute in range(300, 305)
    ] + [
        bar(minute, 100.8, high=100.9, low=100.6) for minute in range(305, 310)
    ]
    packet = observer.classify(rows, at(14, 40))

    assert packet["state"] == "bull_fomc_post_press_acceptance"


def test_observer_blocks_stale_price_session(tmp_path: Path):
    packet = observer.observe(
        pre_event_rows(), signal("2026-12-08"), now=at(13, 56),
        output_path=tmp_path / "out.json", state_path=tmp_path / "state.json",
        db_path=tmp_path / "ledger.db",
    )

    assert packet["state"] == "blocked_stale_source"
    assert not (tmp_path / "out.json").exists()


def test_observer_deduplicates_alert_and_episode(tmp_path: Path):
    messages: list[str] = []
    kwargs = {
        "now": at(13, 56),
        "output_path": tmp_path / "out.json",
        "state_path": tmp_path / "state.json",
        "db_path": tmp_path / "ledger.db",
        "notifier": messages.append,
    }
    first = observer.observe(pre_event_rows(), signal(), **kwargs)
    second = observer.observe(pre_event_rows(), signal(), **kwargs)

    assert first["state"] == "fomc_range_frozen"
    assert second["state"] == "fomc_range_frozen"
    assert len(messages) == 1
    with sqlite3.connect(tmp_path / "ledger.db") as con:
        assert con.execute(
            "SELECT COUNT(*) FROM signal_episodes WHERE setup_type='fomc_observer'"
        ).fetchone()[0] == 1
