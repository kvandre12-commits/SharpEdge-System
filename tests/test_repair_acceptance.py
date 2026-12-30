"""Acceptance tests for the 2026-12-11 minimal repairs R3 -> R2 -> R1.

Each test names the repair it gates. Strategy logic (evaluator outputs,
levels, vetoes) must remain byte-identical; these tests prove delivery and
measurement behavior only. No test here asserts market predictions.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import episode_ledger as ledger
import monitor_trade_card_activation as monitor

ET = ZoneInfo("America/New_York")


def minute(day: int, hour: int, minute_: int, close: float, *, high=None, low=None):
    return {
        "time": dt.datetime(2026, 12, day, hour, minute_, tzinfo=ET),
        "open": close,
        "close": close,
        "high": close if high is None else high,
        "low": close if low is None else low,
        "volume": 100,
    }


def bull_card(spot: float = 100.0, checked: str = "2026-12-04T10:00:00-05:00"):
    return {
        "checked_at": checked,
        "state": "bull_activated",
        "spot": spot,
        "reason": "repair",
        "evidence": ["two closes"],
        "targets": [102.0],
        "invalidation": 99.0,
    }


# --------------------------------------------------------------------------- #
# R3b — grading boundary must exclude the 16:00 extended-hours bar
# --------------------------------------------------------------------------- #
def test_r3b_regular_rows_exclude_1600_bar():
    rows = [
        minute(9, 15, 59, 724.63, high=724.96, low=724.26),
        minute(9, 16, 0, 726.03, high=726.23, low=725.90),
    ]
    kept = ledger._regular_rows(rows, dt.date(2026, 12, 9))
    assert [r["time"].time() for r in kept] == [dt.time(15, 59)]


def test_r3b_settle_uses_1559_close_not_1600_print(tmp_path: Path):
    db = tmp_path / "ledger.db"
    rows = [
        minute(9, 10, 0, 723.75),
        minute(9, 15, 59, 724.63, high=724.96, low=724.26),
        minute(9, 16, 0, 726.03, high=726.23, low=725.90),
    ]
    card = bull_card(spot=723.75, checked="2026-12-09T11:51:19-05:00")
    card["state"] = "bear_activated"
    card["targets"] = [719.66]
    card["invalidation"] = 725.27
    result = ledger.record_and_settle(
        db, card, rows, dt.datetime(2026, 12, 9, 16, 1, tzinfo=ET)
    )
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    out = con.execute(
        "SELECT * FROM episode_outcomes WHERE episode_id=?", (result["episode_id"],)
    ).fetchone()
    # Regular close (15:59) grading: price never reached 725.27 in-session.
    assert out["invalidation_hit"] == 0
    expected_eod = (723.75 - 724.63) / 723.75 * 100  # bear directional
    assert abs(out["directional_return_eod_pct"] - expected_eod) < 1e-9


# --------------------------------------------------------------------------- #
# R3a — morning backfill settles yesterday; idempotent; no-rows is a no-op
# --------------------------------------------------------------------------- #
def test_r3a_backfill_settles_tracking_episode_idempotently(tmp_path: Path):
    db = tmp_path / "ledger.db"
    morning = [minute(4, 10, 0, 100.0)]
    ledger.record_and_settle(
        db, bull_card(), morning, dt.datetime(2026, 12, 4, 10, 0, tzinfo=ET)
    )
    full_day = [
        minute(4, 10, 0, 100.0),
        minute(4, 10, 15, 101.0),
        minute(4, 11, 0, 102.0),
        minute(4, 15, 59, 103.0),
    ]
    fetcher = lambda day, symbol="SPY": full_day  # noqa: E731
    updated = ledger.settle_session_from_feed(db, dt.date(2026, 12, 4), fetcher=fetcher)
    assert updated >= 1
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    row1 = dict(con.execute("SELECT * FROM episode_outcomes").fetchone())
    assert row1["status"] == "settled"
    assert row1["directional_return_eod_pct"] is not None
    # Idempotent: second call leaves the row identical.
    ledger.settle_session_from_feed(db, dt.date(2026, 12, 4), fetcher=fetcher)
    row2 = dict(con.execute("SELECT * FROM episode_outcomes").fetchone())
    for key in ("directional_return_eod_pct", "mfe_pct", "mae_pct", "first_hit"):
        assert row1[key] == row2[key]


def test_r3a_backfill_no_rows_is_noop(tmp_path: Path):
    db = tmp_path / "ledger.db"
    con = ledger.connect(db)
    con.close()
    assert ledger.settle_session_from_feed(
        db, dt.date(2026, 12, 4), fetcher=lambda day, symbol="SPY": []
    ) == 0


# --------------------------------------------------------------------------- #
# R2 — invalidation tap reports the ORIGINAL pre-committed thesis
# --------------------------------------------------------------------------- #
def test_r2_breach_helper_strict_cross_and_garbage():
    assert monitor._invalidation_breach(99.5, "bull", 100.0) is True
    assert monitor._invalidation_breach(100.0, "bull", 100.0) is False  # equal: not lost
    assert monitor._invalidation_breach(100.5, "bull", 100.0) is False
    assert monitor._invalidation_breach(734.5, "bear", 734.0) is True
    assert monitor._invalidation_breach(734.0, "bear", 734.0) is False
    assert monitor._invalidation_breach(None, "bull", 100.0) is False
    assert monitor._invalidation_breach("x", "bull", 100.0) is False
    assert monitor._invalidation_breach(True, "bull", 100.0) is False


def _run_one_cycle(tmp_path: Path, card: dict, state: dict, delivered: list):
    state_path = tmp_path / "state.json"
    output_path = tmp_path / "live.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    def fake_deliver(c, args):
        delivered.append(c)
        return {"channel": "discord", "receipt": {"id": str(len(delivered))}}

    now = dt.datetime.fromisoformat(card["checked_at"])
    args = type(
        "A",
        (),
        {
            "discord": True,
            "notification_id": 1,
            "episode_db": None,
            "once": True,
            "date": str(now.date()),
            "state": str(state_path),
            "output": str(output_path),
            "pdl": 100.0,
            "pdc": 102.0,
            "pdh": 104.0,
            "downside_intermediate": 98.0,
            "interval": 60,
        },
    )()
    with (
        patch.object(monitor, "fetch_symbol", return_value={"rows": []}),
        patch.object(monitor, "session_packet", return_value={
            "symbol": "SPY",
            "last": card.get("spot"),
            "premarket_high": 101.0,
            "premarket_low": 99.0,
            "vwap": 100.0,
            "regular_5m": [],
            "session_low": card.get("spot"),
        }),
        patch.object(monitor, "evaluate", return_value=dict(card)),
        patch.object(monitor, "deliver", side_effect=fake_deliver),
        patch.object(monitor.dt, "datetime") as mock_dt,
    ):
        mock_dt.now.return_value = now
        mock_dt.fromisoformat = dt.datetime.fromisoformat
        mock_dt.timedelta = dt.timedelta
        mock_dt.time = dt.time
        monitor.run(args)
    return json.loads(state_path.read_text(encoding="utf-8"))


def test_r2_tap_fires_once_on_stored_level(tmp_path: Path):
    # Cycle 1: activation notifies and persists its pre-committed level.
    # Cycle 2: spot breaches that STORED level -> exactly one tap.
    # Cycle 3: deeper breach -> no re-alert (dedup).
    delivered: list = []
    after_act = _run_one_cycle(tmp_path, bull_card(spot=101.0), {}, delivered)
    assert [c["state"] for c in delivered] == ["bull_activated"]
    assert after_act["activations"]["bull"]["invalidation"] == 99.0

    delivered.clear()
    breach = dict(bull_card(spot=98.5), state="waiting")
    after_tap = _run_one_cycle(tmp_path, breach, after_act, delivered)
    assert [c["state"] for c in delivered] == ["bull_invalidated"]
    assert delivered[0]["invalidation"] == 99.0  # original pre-committed level
    assert "bull_invalidated" in after_tap["notified_states"]

    delivered2: list = []
    again = dict(bull_card(spot=98.0), state="waiting")
    _run_one_cycle(tmp_path, again, after_tap, delivered2)
    assert delivered2 == []


def test_r2_no_tap_without_prior_activation(tmp_path: Path):
    state = {"notified_states": []}
    card = dict(bull_card(spot=90.0), state="waiting")  # below 99 but never activated
    delivered: list = []
    _run_one_cycle(tmp_path, card, state, delivered)
    assert delivered == []
