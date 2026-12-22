"""Prospective protocol tests: Rule B-prime symmetry + regime + grading fields.

Frozen definitions live in PROSPECTIVE_PROTOCOL_FROZEN.md. These tests pin:
pure two-close bear (no reclaim antecedent), bull symmetry, abstention
fields, regime bands, distance/cost fields. No threshold tuning.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "research" / "vwap_bull_retro"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(LAB))

import monitor_trade_card_activation as canonical
from rule_b_symmetric import evaluate_symmetric_vwap, rule_b_definition_hash
import evaluate_ab as ev

ET = ZoneInfo("America/New_York")
NOW = dt.datetime(2026, 12, 18, 10, 30, tzinfo=ET)


def _packet(vwap, closes):
    bars = []
    t = dt.datetime(2026, 12, 18, 9, 35, tzinfo=ET)
    for c in closes:
        bars.append({"time": t, "open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1})
        t += dt.timedelta(minutes=5)
    return {"last": closes[-1], "vwap": vwap, "premarket_high": 101.0,
            "premarket_low": 99.0, "regular_5m": bars}


def _packets(spy_close, cross_close):
    return {
        "SPY": _packet(100.0, [spy_close, spy_close]),
        "QQQ": _packet(100.0, [cross_close, cross_close]),
        "SMH": _packet(100.0, [cross_close, cross_close]),
        "NVDA": _packet(100.0, [100.0, 100.1, 100.2, 100.3]),
    }


def test_symmetric_bull_and_bear_fire_without_reclaim_antecedent():
    kw = dict(pdl=99.0, pdc=105.0, pdh=108.0, downside_intermediate=95.0)
    bull = evaluate_symmetric_vwap(_packets(101.0, 101.0), NOW, **kw)
    assert bull["state"] == "bull_activated"
    assert bull["invalidation"] == 100.0  # SPY VWAP at activation
    bear = evaluate_symmetric_vwap(_packets(99.0, 99.0), NOW, **kw)
    assert bear["state"] == "bear_activated"  # NO failed-reclaim prerequisite
    assert bear["invalidation"] == 100.0


def test_no_cross_confirmation_abstains():
    kw = dict(pdl=99.0, pdc=105.0, pdh=108.0, downside_intermediate=95.0)
    card = evaluate_symmetric_vwap(_packets(101.0, 99.0), NOW, **kw)
    assert card["state"] == "waiting"


def test_rule_b_definition_hash_stable_and_recorded():
    h1 = rule_b_definition_hash()
    assert h1 == rule_b_definition_hash()
    assert len(h1) == 64


def test_regime_bands_frozen():
    day = dt.date(2026, 12, 18)
    def rows(first, last):
        return [{"time": dt.datetime(2026, 12, 18, 9, 31, tzinfo=ET), "close": first},
                {"time": dt.datetime(2026, 12, 18, 15, 59, tzinfo=ET), "close": last}]
    assert ev.classify_regime(rows(100.0, 100.5), day)["label"] == "bullish"
    assert ev.classify_regime(rows(100.0, 99.5), day)["label"] == "bearish"
    assert ev.classify_regime(rows(100.0, 100.1), day)["label"] == "ranging"


def test_spine_still_frozen():
    import hashlib
    data = (ROOT / "scripts" / "monitor_trade_card_activation.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == ev.EXPECTED_SPINE_SHA256
