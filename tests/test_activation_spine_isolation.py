"""Deterministic isolation + regression guard for the activation spine.

Proves two things before WATCH may be armed:
  1. The activation monitor is free of any WATCH coupling (both directions).
  2. Its strategy logic (evaluate) is behaviorally frozen to a golden master,
     so adding the WATCH observer changed nothing about the established trade
     card's criteria, targets, or invalidation.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_trade_card_activation as spine

ET = ZoneInfo("America/New_York")


# --------------------------------------------------------------------------
# 1. Isolation: the spine has no knowledge of WATCH, and WATCH never reaches
#    for the spine or its webhook.
# --------------------------------------------------------------------------
def test_spine_has_no_watch_symbols():
    for attribute in ("watch_decision", "load_cockpit_signal", "_signal_field", "WATCH_SIGNAL_MAX_AGE_MINUTES"):
        assert not hasattr(spine, attribute)
    assert "--signal" not in spine.parser().format_help()


def test_spine_source_has_no_watch_or_observer_coupling():
    source = (ROOT / "scripts" / "monitor_trade_card_activation.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "watch_observer" not in lowered
    assert "watch_emerging" not in lowered
    assert "watch_decision" not in lowered


def test_watch_observer_does_not_import_spine_or_its_webhook():
    for name in ("observer.py", "ledger.py", "notify.py"):
        source = (ROOT / "watch_observer" / name).read_text(encoding="utf-8")
        assert "monitor_trade_card_activation" not in source
        # must not fall back to the activation spine's webhook identifiers
        assert "DISCORD_WEBHOOK_URL\"" not in source.replace("WATCH_DISCORD_WEBHOOK_URL", "")
        assert ".operator/discord_webhook_url" not in source
        assert "discord_webhook_url" not in source


# --------------------------------------------------------------------------
# 2. Golden master: evaluate() strategy behavior is unchanged.
# --------------------------------------------------------------------------
PDL, PDC, PDH, DOWN = 736.75, 738.86, 741.32, 732.50


def _bars(closes_highs_lows):
    return [
        {"time": None, "high": high, "low": low, "close": close, "volume": 1.0}
        for close, high, low in closes_highs_lows
    ]


def _packet(symbol, *, last, vwap, bars, pm_high=None, pm_low=None, session_low=None):
    return {
        "symbol": symbol,
        "previous_close": 737.0,
        "last": last,
        "premarket_high": pm_high,
        "premarket_low": pm_low,
        "vwap": vwap,
        "regular_5m": bars,
        "session_low": session_low,
    }


def _bull_packets():
    return {
        "SPY": _packet("SPY", last=738.0, vwap=736.0, pm_high=737.0, pm_low=735.0,
                       bars=_bars([(737.5, 737.6, 737.1), (738.0, 738.2, 737.4)])),
        "QQQ": _packet("QQQ", last=102.0, vwap=100.0, bars=_bars([(101.0, 101.0, 100.5), (102.0, 102.0, 101.5)])),
        "SMH": _packet("SMH", last=52.0, vwap=50.0, bars=_bars([(51.0, 51.0, 50.5), (52.0, 52.0, 51.5)])),
        "NVDA": _packet("NVDA", last=120.0, vwap=119.0,
                        bars=_bars([(120, 121, 100), (120, 121, 99), (120, 121, 98), (120, 121, 99)])),
    }


def _bear_packets():
    return {
        "SPY": _packet("SPY", last=735.0, vwap=736.0, pm_high=737.0, pm_low=734.0,
                       bars=_bars([(736.4, 737.0, 735.0), (735.5, 736.2, 734.8), (735.0, 735.8, 734.5)])),
        "QQQ": _packet("QQQ", last=98.0, vwap=100.0, bars=_bars([(99.0, 99.5, 98.5), (98.0, 98.5, 97.5)])),
        "SMH": _packet("SMH", last=48.0, vwap=50.0, bars=_bars([(49.0, 49.5, 48.5), (48.0, 48.5, 47.5)])),
        "NVDA": _packet("NVDA", last=120.0, vwap=119.0, bars=[]),
    }


def _evaluate(packets, now):
    return spine.evaluate(packets, now, pdl=PDL, pdc=PDC, pdh=PDH, downside_intermediate=DOWN)


def test_golden_bull_activated():
    card = _evaluate(_bull_packets(), dt.datetime(2026, 12, 16, 10, 0, tzinfo=ET))
    assert card["state"] == "bull_activated"
    assert card["invalidation"] == 737.0
    # Outcome-first golden (2026-12-22): [1R primary 739.00, PDC, PDH].
    # 738.00 spot + 1.00 risk (gate 737.00) = 739.00; PDC/PDH are stretch.
    assert card["targets"] == [739.0, PDC, PDH]


def test_golden_bear_activated():
    card = _evaluate(_bear_packets(), dt.datetime(2026, 12, 16, 10, 0, tzinfo=ET))
    assert card["state"] == "bear_activated"
    assert card["invalidation"] == 736.0
    # Outcome-first golden (2026-12-22): [1R primary 734.00, DOWN].
    # 735.00 spot - 1.00 risk (VWAP 736.00) = 734.00, which coincides with the
    # premarket low, so it appears once; DOWN (732.50) remains as stretch.
    assert card["targets"] == [734.0, DOWN]


def test_golden_pre_open_window_waits():
    card = _evaluate(_bull_packets(), dt.datetime(2026, 12, 16, 9, 35, tzinfo=ET))
    assert card["state"] == "waiting"
    assert card["reason"] == "waiting for two completed post-open five-minute bars"


def test_golden_insufficient_bars_waits():
    packets = _bull_packets()
    packets["SPY"]["regular_5m"] = _bars([(738.0, 738.2, 737.4)])  # only one bar
    card = _evaluate(packets, dt.datetime(2026, 12, 16, 10, 0, tzinfo=ET))
    assert card["state"] == "waiting"
    assert card["reason"] == "post-open bars or VWAP unavailable"
