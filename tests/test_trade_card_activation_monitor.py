from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_trade_card_activation as monitor
import pytest


evaluate = monitor.evaluate

ET = ZoneInfo("America/New_York")


def bar(minute: int, close: float, *, high: float | None = None, low: float | None = None):
    return {
        "time": dt.datetime(2026, 12, 4, 9, minute, tzinfo=ET),
        "close": close,
        "high": high if high is not None else close,
        "low": low if low is not None else close,
        "volume": 100,
    }


def packet(symbol: str, closes: list[float], value: float, *, lows: list[float] | None = None, highs: list[float] | None = None):
    lows = lows or closes
    highs = highs or closes
    bars = [bar(30 + index * 5, close, high=highs[index], low=lows[index]) for index, close in enumerate(closes)]
    return {
        "symbol": symbol,
        "previous_close": 100.0,
        "last": closes[-1],
        "premarket_high": 735.80 if symbol == "SPY" else max(closes),
        "premarket_low": 729.69 if symbol == "SPY" else min(lows),
        "vwap": value,
        "regular_5m": bars,
        "session_low": min(lows),
    }


def base_packets():
    return {
        "SPY": packet("SPY", [736.2, 736.8, 737.0, 737.2], 735.9),
        "QQQ": packet("QQQ", [660.0, 661.0, 662.0, 663.0], 660.5),
        "SMH": packet("SMH", [450.0, 451.0, 452.0, 453.0], 450.5),
        "NVDA": packet("NVDA", [143.0, 142.8, 143.2, 143.5], 143.0, lows=[142.9, 142.6, 143.0, 143.3]),
    }


def check(packets, hour=9, minute=55):
    return evaluate(
        packets,
        dt.datetime(2026, 12, 4, hour, minute, tzinfo=ET),
        pdl=736.75,
        pdc=738.86,
        pdh=741.32,
        downside_intermediate=732.50,
    )


def test_waits_until_two_post_open_bars_complete():
    result = check(base_packets(), hour=9, minute=35)
    assert result["state"] == "waiting"
    assert "two completed" in result["reason"]


def test_bull_branch_activates_with_acceptance_and_cross_confirmation():
    result = check(base_packets())
    assert result["state"] == "bull_activated"
    assert result["invalidation"] == 736.75
    # Canonical (System) outcome-first contract since mission 5: primary
    # graded target = 1R from invalidation (736.75 + 0.45 = 737.65),
    # structural stretch follows. (Was Cards-twin raw [pdc, pdh].)
    assert result["targets"][0] == pytest.approx(737.65)
    assert result["targets"][1:] == [738.86, 741.32]


def test_bull_branch_becomes_no_chase_after_gap_target_is_reached():
    packets = base_packets()
    packets["SPY"]["last"] = 739.10
    packets["SPY"]["regular_5m"][-1]["close"] = 739.10
    result = check(packets)
    assert result["state"] == "bull_completed_no_chase"


def bearish_packets():
    return {
        "SPY": packet("SPY", [734.2, 734.0, 733.7, 733.4], 734.0, highs=[734.4, 734.2, 733.9, 733.6]),
        "QQQ": packet("QQQ", [660.2, 660.0, 659.5, 659.2], 660.1),
        "SMH": packet("SMH", [450.2, 450.0, 449.4, 449.1], 450.1),
        "NVDA": packet("NVDA", [143.0, 142.8, 142.6, 142.4], 142.8),
    }


def test_bear_branch_activates_after_failed_vwap_reclaim_with_confirmation():
    result = check(bearish_packets())
    assert result["state"] == "bear_activated"
    assert result["invalidation"] == 734.0
    # Canonical outcome-first: primary = 1R from the VWAP invalidation
    # toward spot (between invalidation and first stretch level);
    # stretch = [downside_intermediate, pm_low].
    assert result["targets"][0] < result["invalidation"]
    assert result["targets"][1:] == [732.50, 729.69]


def test_bear_branch_becomes_no_chase_after_first_target_is_reached():
    packets = bearish_packets()
    packets["SPY"]["last"] = 731.0
    packets["SPY"]["regular_5m"][-1]["close"] = 731.0
    result = check(packets)
    assert result["state"] == "bear_completed_no_chase"


def test_discord_delivery_is_primary_when_enabled():
    card = check(base_packets())
    args = SimpleNamespace(discord=True, notification_id=123)
    receipt = {"id": "123", "channel_id": "456", "timestamp": "now", "token": "never-store"}
    with patch.object(monitor, "send_discord", return_value=receipt) as send_mock:
        assert monitor.deliver(card, args) == {
            "channel": "discord",
            "receipt": {"id": "123", "channel_id": "456", "timestamp": "now"},
        }
    message = send_mock.call_args.args[0]
    assert "SharpEdge BULL card activated" in message
    assert "no broker action was placed" in message


def test_discord_failure_falls_back_to_termux():
    card = check(base_packets())
    args = SimpleNamespace(discord=True, notification_id=123)
    with (
        patch.object(monitor, "send_discord", side_effect=RuntimeError("offline")),
        patch.object(monitor, "termux_notify") as fallback_mock,
    ):
        assert monitor.deliver(card, args) == {"channel": "termux_fallback", "receipt": {}}
    fallback_mock.assert_called_once()
