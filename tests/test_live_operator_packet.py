"""The live activation engine maps faithfully into the widget packet, and --
critically -- never promotes a confirmed branch into an instruction to act.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_live_operator_packet import assemble_live_packet, map_state  # noqa: E402

CTX = dict(symbol="SPY", pdl=725.67, pdc=728.08, pdh=736.2,
           day_chg=0.4, prior_session="2026-12-04", live_premarket=True)

BULL = {
    "checked_at": "2026-12-07T10:05:00-05:00", "spot": 730.5, "premarket_high": 729.86,
    "premarket_low": 725.0, "vwap": 728.0, "bull_gate": 729.86, "gap_target": 728.08,
    "upper_target": 736.2, "downside_intermediate": 729.86, "state": "bull_activated",
    "reason": "repair branch confirmed", "invalidation": 729.86, "targets": [728.08, 736.2],
    "evidence": ["two SPY closes above gate", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
}
BEAR = {**BULL, "state": "bear_activated", "reason": "continuation confirmed",
        "invalidation": 728.0, "targets": [725.0, 722.0]}
WAITING = {"checked_at": "2026-12-07T09:35:00-05:00", "spot": 726.0, "vwap": 727.0,
           "bull_gate": 729.86, "gap_target": 728.08, "upper_target": 736.2,
           "premarket_high": 729.86, "premarket_low": 725.0, "state": "waiting",
           "reason": "neither branch has full confirmation"}
NOCHASE = {**BULL, "state": "bull_completed_no_chase",
           "reason": "confirmation arrived after objective reached"}
ERROR = {"state": "error", "reason": "fetch failed", "checked_at": "2026-12-07T10:00:00-05:00"}

ACTIVATED = ("bull_activated", "bear_activated")


def test_waiting_is_blocked_plan():
    p = assemble_live_packet(WAITING, **CTX)
    tp = p["trade_permission"]
    assert tp["trade_gate"] == "BLOCK"
    assert tp["bias"] == "NEUTRAL"
    assert tp["trade_permission_score"] == 0


def test_bull_activated_is_amber_review_not_go():
    p = assemble_live_packet(BULL, **CTX)
    tp = p["trade_permission"]
    assert tp["trade_gate"] == "REVIEW"          # amber in the widget, not green
    assert tp["trade_gate"] not in ("GO", "ALLOW")
    assert not tp["trade_gate"].startswith("ALLOW")
    assert tp["bias"] == "BULL"
    assert tp["trade_permission_score"] == 3     # three pieces of evidence
    # authority stays with the operator -- must be stated in the warnings
    assert any("decision required" in w.lower() for w in tp["warning_reasons"])
    assert BULL["evidence"] == tp["supporting_reasons"]
    assert p["target_plan"]["price"] == 728.08


def test_bear_activated_is_review_bearish():
    p = assemble_live_packet(BEAR, **CTX)
    tp = p["trade_permission"]
    assert tp["trade_gate"] == "REVIEW"
    assert tp["bias"] == "BEAR"
    assert any("decision required" in w.lower() for w in tp["warning_reasons"])


def test_no_chase_is_stand_down():
    p = assemble_live_packet(NOCHASE, **CTX)
    tp = p["trade_permission"]
    assert tp["trade_gate"] == "STAND DOWN"      # red in the widget
    assert tp["trade_permission_score"] == 0
    assert any("no chase" in w.lower() for w in tp["warning_reasons"])


def test_error_is_blocked():
    p = assemble_live_packet(ERROR, **CTX)
    assert p["trade_permission"]["trade_gate"] == "BLOCK"
    assert p["trade_permission"]["bias"] == "NEUTRAL"


def test_no_state_ever_emits_go_or_allow():
    for card in (WAITING, BULL, BEAR, NOCHASE, ERROR):
        gate = assemble_live_packet(card, **CTX)["trade_permission"]["trade_gate"]
        assert gate != "GO" and not gate.startswith("ALLOW"), f"{card['state']} -> {gate}"


def test_schema_matches_widget_contract():
    p = assemble_live_packet(BULL, **CTX)
    assert p["schema"] == "sharpedge.signal.v1"
    for key in ("ts", "spot", "day_chg", "reference_levels", "micro", "setup_tag",
                "trade_permission", "target_plan", "setup_cards", "decision_receipt",
                "source_freshness", "provenance"):
        assert key in p, f"missing {key}"
    assert set(p["reference_levels"]) == {"PDH", "PDL", "PDC", "ORH", "ORL"}
    assert set(p["micro"]) == {"ch_hi", "ch_lo"}
    for key in ("trade_gate", "trade_permission_score", "bias", "bias_strength",
                "supporting_reasons", "warning_reasons"):
        assert key in p["trade_permission"], f"missing trade_permission.{key}"


def test_map_state_targets_surface_invalidation():
    m = map_state(BULL)
    assert m["invalidation"] == 729.86
    assert m["targets"] == [728.08, 736.2]
