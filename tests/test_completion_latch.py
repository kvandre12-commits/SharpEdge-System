"""Completion-latch tests: the \"done\" print fires after the little bounce.

Regression (2026-12-14): bear activation 10:55 ET, targets 706.08 then
701.79. Price drifted through a lower-highs bounce, flushed to 699.21 --
but the evaluator re-derives failed_vwap_reclaim fresh each cycle, so by
the time spot reached the first target the confirmation window had expired
and no completion card ever printed. The latch reads the STORED activation
only; evaluator thresholds/levels are untouched.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_trade_card_activation as monitor

ET = ZoneInfo("America/New_York")


def bar(hour: int, minute: int, *, high: float, low: float, close: float):
    return {
        "time": dt.datetime(2026, 12, 14, hour, minute, tzinfo=ET),
        "high": high,
        "low": low,
        "close": close,
        "volume": 100,
    }


def bear_state():
    return {
        "notified_states": ["bear_activated"],
        "activations": {
            "bear": {
                "state": "bear_activated",
                "checked_at": "2026-12-14T10:55:47-05:00",
                "spot": 708.22,
                "invalidation": 709.35,
                "targets": [701.79, 706.08],
            }
        },
    }


def waiting_card(spot: float):
    return {"state": "waiting", "spot": spot, "checked_at": "2026-12-14T12:20:00-05:00"}


def test_bear_completion_latches_on_spot_cross_after_bounce():
    # Spot now below the stored first target; evaluator would say "waiting"
    # (fresh-confirmation window expired). Latch must still print "done".
    tap = monitor._completion_tap(waiting_card(701.50), bear_state())
    assert tap is not None
    assert tap["state"] == "bear_completed_no_chase"
    assert tap["targets"] == [701.79, 706.08]
    assert tap["invalidation"] == 709.35


def test_bear_completion_latches_on_post_activation_low_wick():
    # Spot bounced back above target, but a completed bar after activation
    # wicked through it (the in-between bounce case).
    bars = [
        bar(10, 55, high=708.48, low=707.71, close=708.27),   # completes 11:00, pre/post boundary
        bar(11, 0, high=708.50, low=707.55, close=708.48),
        bar(11, 30, high=707.69, low=705.93, close=706.17),   # first target area
        bar(12, 15, high=703.06, low=700.21, close=701.23),   # through 701.79
    ]
    tap = monitor._completion_tap(waiting_card(702.30), bear_state(), bars)
    assert tap is not None
    assert tap["state"] == "bear_completed_no_chase"
    assert tap["post_activation_extreme"] == 700.21


def test_bear_completion_silent_before_target():
    bars = [bar(11, 30, high=707.69, low=705.93, close=706.17)]
    assert monitor._completion_tap(waiting_card(706.50), bear_state(), bars) is None


def test_no_latch_without_notified_activation():
    state = bear_state()
    state["notified_states"] = []
    assert monitor._completion_tap(waiting_card(700.00), state) is None


def test_no_latch_twice():
    state = bear_state()
    state["notified_states"] = ["bear_activated", "bear_completed_no_chase"]
    assert monitor._completion_tap(waiting_card(700.00), state) is None


def test_bull_completion_latches_on_spot_cross():
    state = {
        "notified_states": ["bull_activated"],
        "activations": {
            "bull": {
                "state": "bull_activated",
                "checked_at": "2026-12-14T10:00:00-05:00",
                "spot": 705.00,
                "invalidation": 704.00,
                "targets": [708.00, 711.00],
            }
        },
    }
    tap = monitor._completion_tap(waiting_card(708.50), state)
    assert tap is not None
    assert tap["state"] == "bull_completed_no_chase"


def test_completion_tap_survives_garbage():
    assert monitor._completion_tap(waiting_card(700.0), {}) is None
    bad = bear_state()
    bad["activations"]["bear"]["targets"] = ["soon"]
    assert monitor._completion_tap(waiting_card(700.0), bad) is None
    bad2 = bear_state()
    bad2["activations"]["bear"]["checked_at"] = "not-a-time"
    assert monitor._completion_tap(waiting_card(703.0), bad2, [bar(11, 0, high=708.0, low=707.0, close=707.5)]) is None


def test_completion_notification_text():
    card = {
        "state": "bear_completed_no_chase",
        "spot": 701.23,
        "targets": [701.79, 706.08],
    }
    title, content = monitor.notification_text(card)
    assert title == "SharpEdge downside TARGET HIT \u2014 still live"
    assert "701.23" in content
    assert "701.79" in content
    assert "no chase" in content
    assert "not declared done" in content
