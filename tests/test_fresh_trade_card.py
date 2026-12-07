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


def test_build_signal_matches_widget_schema():
    signal = build_signal_from_trade_card(_card())
    assert signal["schema"] == "sharpedge.signal.v1"
    assert signal["ts"] == "2026-12-04T09:35:00-05:00"
    assert signal["spot"] == 734.0
    assert signal["day_chg"] == -0.658
    assert signal["vwap"] == 734.5
    assert signal["reference_levels"] == {
        "PDH": 741.32, "PDL": 736.75, "PDC": 738.86, "ORH": None, "ORL": None,
    }
    # channel hi/lo = premarket hi/lo (the exact field names the widget reads)
    assert signal["micro"] == {"ch_hi": 737.44, "ch_lo": 729.69}

    # A fresh pre-confirmation plan is non-actionable.
    tp = signal["trade_permission"]
    assert tp["trade_gate"] == "BLOCK"
    assert tp["bias"] == "NEUTRAL" and tp["trade_permission_score"] == 0
    assert tp["warning_reasons"]  # stand-down list carried

    assert signal["decision_receipt"]["gate"] == "BLOCK"
    assert "738.86" in signal["target_plan"]["likely_travel"]

    cards = {c["tag"]: c for c in signal["setup_cards"]}
    assert set(cards) == {"BULL REPAIR", "BEAR CONTINUATION"}
    assert cards["BULL REPAIR"]["bias"] == "CALLS"
    assert cards["BEAR CONTINUATION"]["bias"] == "PUTS"

    # Must carry every top-level key the viewer dereferences.
    for key in (
        "ts", "spot", "day_chg", "vwap", "reference_levels", "micro",
        "setup_tag", "trade_permission", "target_plan", "setup_cards",
        "decision_receipt", "source_freshness", "provenance",
    ):
        assert key in signal, f"missing widget key: {key}"


def test_build_signal_handles_missing_premarket():
    # Weekend / pre-open: no premarket -> rails are None but the packet is still
    # well-formed (no 'None' leaking into number fields; strings show n/a).
    bars = [
        {"date": "2026-12-03", "high": 741.32, "low": 736.75, "close": 738.86},
        {"date": "2026-12-06", "high": 739.0, "low": 731.0, "close": 733.0},
    ]
    card = assemble_card(
        bars, [], "2026-12-06",
        generated_at="2026-12-06T08:00:00-05:00", spot=723.3,
    )
    signal = build_signal_from_trade_card(card)
    assert signal["micro"] == {"ch_hi": None, "ch_lo": None}
    assert signal["reference_levels"]["PDL"] == 736.75
    assert "n/a" in signal["target_plan"]["likely_travel"]  # downside rail absent
    assert signal["trade_permission"]["trade_gate"] == "BLOCK"
