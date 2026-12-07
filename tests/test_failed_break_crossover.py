"""Crossover regression tests for the failed-break label inversion.

Before the base-side fix, a level's failed-break type was decided by its
STATIC name (ORH/PDH=resistance, ORL/PDL=support). Once price crossed a level
(e.g. accepted above PDH so PDH now acts as support), a genuine bullish
bear-trap (dip below + reclaim) was mislabelled a bearish FAILED BREAKOUT.

These tests pin the correct, price-aware behaviour. Each would fail under the
old static-role engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))

from failed_break_interpreter import collect_failed_break_events
from level_state_engine import build_level_state_map


def test_pdh_crossover_dip_reclaim_is_failed_breakdown_not_breakout():
    # Price accepts ABOVE PDH (100), stabs below, and reclaims. PDH is now
    # acting as support, so this is a bullish FAILED BREAKDOWN. The stab bar's
    # close-below (bar 2) is what the OLD engine latched onto as a bearish
    # FAILED BREAKOUT -- the exact inversion Kurtis flagged.
    bars = [
        (0, 100.10, 100.40, 100.05, 100.30, 1000),  # base established above
        (1, 100.25, 100.28, 100.15, 100.22, 1000),  # accepted above
        (2, 100.20, 100.22, 99.60, 99.80, 1500),    # stab below, close below
        (3, 99.85, 100.05, 99.75, 100.02, 1200),    # reclaim (high stays < buffer)
    ]
    states = build_level_state_map(bars, {"PDH": 100.0})
    pdh = states["PDH"]

    assert pdh["role"] == "resistance"  # nominal character unchanged
    assert pdh["event_state"] == "failed_break_reclaimed"
    assert pdh["failed_break_candidate"] == "FAILED BREAKDOWN"

    events = collect_failed_break_events(states)
    assert events, "crossover failed breakdown should be surfaced"
    assert events[0]["tag"] == "FAILED BREAKDOWN"
    assert events[0]["bias"] == "CALLS"  # bullish, not bearish


def test_pdl_crossover_poke_reject_is_failed_breakout():
    # Price holds BELOW PDL (100) (PDL acting as resistance), pokes above and
    # is rejected back below -> bearish FAILED BREAKOUT, even though PDL is a
    # nominally "support" level.
    bars = [
        (0, 99.90, 99.95, 99.60, 99.70, 1000),   # base established below
        (1, 99.75, 99.80, 99.72, 99.78, 1000),   # accepted below
        (2, 99.80, 100.40, 99.78, 100.20, 1500), # poke above, close above
        (3, 100.15, 100.18, 99.80, 99.85, 1200), # rejected back below
    ]
    states = build_level_state_map(bars, {"PDL": 100.0})
    pdl = states["PDL"]

    assert pdl["role"] == "support"  # nominal character unchanged
    assert pdl["event_state"] == "failed_break_rejected"
    assert pdl["failed_break_candidate"] == "FAILED BREAKOUT"

    events = collect_failed_break_events(states)
    assert events, "crossover failed breakout should be surfaced"
    assert events[0]["tag"] == "FAILED BREAKOUT"
    assert events[0]["bias"] == "PUTS"  # bearish


def test_clean_breakout_is_not_a_failed_break():
    # Regression guard: price rising from a lower base and accepting above PDH
    # is a clean breakout, NOT a failed breakdown. The base-side gate must keep
    # the early pre-breakout lows from masquerading as a bear trap.
    bars = [
        (0, 99.82, 99.95, 99.78, 99.90, 900),
        (1, 99.90, 100.18, 99.88, 100.12, 1100),
        (2, 100.12, 100.26, 100.10, 100.20, 1200),
        (3, 100.20, 100.30, 100.16, 100.24, 1300),
    ]
    states = build_level_state_map(bars, {"PDH": 100.0})
    pdh = states["PDH"]

    assert pdh["event_state"] == "accepted_above_resistance"
    assert pdh["failed_break_candidate"] is None
    assert collect_failed_break_events(states) == []
