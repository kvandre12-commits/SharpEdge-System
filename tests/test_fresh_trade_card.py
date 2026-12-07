"""Offline tests for fresh trade-card assembly and operator-packet conversion."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "phone_companion"))

from build_fresh_trade_card import assemble_card  # noqa: E402
from build_trade_card_operator_packet import build_signal_from_trade_card  # noqa: E402

DAILY = [
    {"date": "2026-12-03", "high": 741.32, "low": 736.75, "close": 738.86},
    {"date": "2026-12-04", "high": 739.0, "low": 731.0, "close": 733.0},  # today, forming
]
INTRADAY = [
    {"minute_of_day": 300, "high": 732.50, "low": 730.00, "close": 731.00, "volume": 1000},
    {"minute_of_day": 540, "high": 737.44, "low": 729.69, "close": 737.00, "volume": 2000},
    {"minute_of_day": 575, "high": 735.00, "low": 733.00, "close": 734.00, "volume": 3000},
]


def _card():
    return assemble_card(
        DAILY,
        INTRADAY,
        "2026-12-04",
        generated_at="2026-12-04T09:35:00-05:00",
        spot=734.00,
        balance_cutoff_min=480,
    )


def test_assemble_card_reference_map_and_branches():
    card = _card()
    ref = card["reference_map"]
    assert ref["PDH"] == 741.32 and ref["PDL"] == 736.75 and ref["PDC"] == 738.86
    assert ref["prior_session_date"] == "2026-12-03"  # not today's forming bar
    assert ref["premarket_high"] == 737.44 and ref["premarket_low"] == 729.69
    assert ref["overnight_balance_high"] == 732.50
    assert ref["bull_gate"] == 737.44          # max(premarket_high, PDL)
    assert ref["downside_intermediate"] == 732.50
    assert ref["vwap"] == 734.5

    assert card["spot"] == 734.0
    assert card["day_chg"] == -0.658           # (734-738.86)/738.86*100

    bull = card["branches"]["bull_repair"]
    bear = card["branches"]["bear_continuation"]
    assert bull["bias"] == "CALLS" and bull["trigger"] == 737.44
    assert bull["objectives"] == [738.86, 741.32]
    assert bear["bias"] == "PUTS" and bear["trigger"] == 736.75
    assert bear["invalidation"] == 734.5
    assert bear["objectives"] == [732.50, 729.69]


def test_stale_premarket_from_another_day_is_not_used():
    # Market-closed case: the intraday fetch carries a PRIOR session's premarket.
    # Rows dated other than today must not leak into today's rails.
    stale = [
        {"minute_of_day": 300, "high": 732.5, "low": 730.0, "close": 731.0,
         "volume": 1000, "date": "2026-12-04"},
        {"minute_of_day": 540, "high": 737.44, "low": 729.69, "close": 737.0,
         "volume": 2000, "date": "2026-12-04"},
    ]
    card = assemble_card(
        DAILY, stale, "2026-12-07",  # a later day; stale rows are Dec 4
        generated_at="2026-12-07T08:00:00-05:00", spot=723.3,
    )
    ref = card["reference_map"]
    assert ref["premarket_high"] is None
    assert ref["overnight_balance_high"] is None
    assert ref["downside_intermediate"] is None
    assert ref["live_premarket"] is False
    assert ref["bull_gate"] == ref["PDL"]  # falls back to PDL, no stale gate


def test_build_signal_from_trade_card():
    signal = build_signal_from_trade_card(_card())
    assert signal["schema"] == "sharpedge.signal.v1"
    assert signal["spot"] == 734.0
    assert signal["day_chg_pct"] == -0.658
    assert signal["reference_levels"] == {
        "PDH": 741.32, "PDL": 736.75, "PDC": 738.86, "ORH": None, "ORL": None,
    }
    assert signal["micro"]["bull_gate"] == 737.44
    assert signal["micro"]["overnight_balance_high"] == 732.50
    assert signal["micro"]["vwap"] == 734.5

    # A fresh pre-confirmation plan is non-actionable.
    assert signal["bias"] == "NEUTRAL"
    assert signal["trade_permission"]["gate"] == "CAUTION"
    assert signal["trade_permission"]["warnings"]  # stand-down list carried

    assert signal["target_plan"]["upside"] == [738.86, 741.32]
    assert signal["target_plan"]["downside"] == [732.50, 729.69]

    names = [c["name"] for c in signal["setup_cards"]]
    assert names == ["BULL REPAIR", "BEAR CONTINUATION"]
    assert signal["setup_cards"][0]["objectives"] == [738.86, 741.32]
