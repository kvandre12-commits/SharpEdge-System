"""Rising-vol stamp on the trade card (Kurtis, 2026-12-30).

The monitor's volatility_read mirrors cockpit/setups.read_volatility_structure:
Bollinger-width slope on completed 5m closes, squeeze = compression + narrow
channel. The stamp is advisory context on the card + Discord text; activation
logic (states/gates/targets) must be unchanged by it.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import monitor_trade_card_activation as monitor
import pytest

ET = ZoneInfo("America/New_York")
NOW = dt.datetime(2026, 12, 4, 10, 30, tzinfo=ET)


def _packet(closes, vwap_value, *, pm_high=735.80, pm_low=729.69):
    bars = [{"close": c, "high": c, "low": c} for c in closes]
    return {
        "symbol": "SPY",
        "previous_close": 100.0,
        "last": closes[-1],
        "premarket_high": pm_high,
        "premarket_low": pm_low,
        "vwap": vwap_value,
        "regular_5m": bars,
        "session_low": min(closes),
    }


def _packets(spy_closes):
    return {
        "SPY": _packet(spy_closes, 735.9),
        "QQQ": _packet([660.0, 661.0, 662.0, 663.0, 664.0, 665.0], 660.5),
        "SMH": _packet([300.0, 301.0, 302.0, 303.0, 304.0, 305.0], 300.5),
        "NVDA": _packet([150.0, 151.0, 152.0, 153.0, 154.0, 155.0], 150.5),
    }


def _evaluate(spy_closes):
    return monitor.evaluate(
        _packets(spy_closes), NOW,
        pdl=736.75, pdc=738.86, pdh=741.32, downside_intermediate=732.50,
    )


EXPANDING = [736.2, 736.8, 737.0, 737.2] + [740.0 + (i**2) * 0.05 for i in range(26)]


def test_expanding_tape_stamps_expansion_on_card_and_discord():
    card = _evaluate(EXPANDING)
    assert card["volatility_state"] == "expansion"
    assert card["volatility_context"].startswith("vol expansion (BB width ")
    assert card["volatility_compressed"] is False
    assert "vol expansion (BB width" in monitor.discord_text(card)


def test_insufficient_history_stamps_unknown():
    card = _evaluate([736.2, 736.8])
    assert card["volatility_state"] == "unknown"
    assert "insufficient 5m history" in card["volatility_context"]


def test_stamp_does_not_change_activation_states():
    # Canonical monitor (System, mission 5): outcome-first targets --
    # primary = 1R from invalidation (736.75 + (737.2-736.75) = 737.65),
    # stretch [pdc, pdh] retained as context, never the grade.
    # (Was: Cards twin asserted raw [738.86, 741.32].)
    short = _evaluate([736.2, 736.8, 737.0, 737.2])
    assert short["state"] == "bull_activated"
    assert "volatility_state" in short and "volatility_context" in short
    assert short["targets"][0] == pytest.approx(737.65)
    assert short["targets"][1:] == [738.86, 741.32]
