"""Cost haircut + breakeven math for the same-day breakout backtest.

Guards the one claim that decides survive-or-die: once account friction is
applied, does any strength/side row keep a positive expectancy, and is the
breakeven cost reported honestly.
"""

from __future__ import annotations

import pandas as pd

from scripts.backtest_same_day_breakouts import build_summary


def _trades() -> pd.DataFrame:
    # One group (strength 2, long): gross avg = 0.0015 -> breakeven 15 bps.
    return pd.DataFrame(
        [
            {"permission_strength_live": 2, "side": "long", "ret": 0.002,
             "aggression_mult": 0.5, "outcome": "close"},
            {"permission_strength_live": 2, "side": "long", "ret": 0.001,
             "aggression_mult": 0.5, "outcome": "close"},
        ]
    )


def test_breakeven_is_gross_edge_in_bps():
    s = build_summary(_trades(), cost_bps=0.0)
    row = s.iloc[0]
    assert row["avg_ret"] == 0.0015
    assert row["breakeven_bps"] == 15.0  # gross edge expressed as round-trip bps
    # Zero cost must not change gross vs net.
    assert row["avg_ret_net"] == row["avg_ret"]
    assert row["winrate"] == 1.0 and row["winrate_net"] == 1.0


def test_cost_haircut_erodes_edge_and_winrate():
    s = build_summary(_trades(), cost_bps=10.0)  # 10 bps round-trip
    row = s.iloc[0]
    # Net avg = 0.0015 - 0.001 = 0.0005.
    assert abs(row["avg_ret_net"] - 0.0005) < 1e-12
    # Gross breakeven is unchanged (it describes the gross edge, not the cost).
    assert row["breakeven_bps"] == 15.0
    # The 0.001 trade nets to exactly 0.0 -> no longer a winner.
    assert row["winrate"] == 1.0
    assert row["winrate_net"] == 0.5


def test_cost_above_breakeven_turns_edge_negative():
    s = build_summary(_trades(), cost_bps=20.0)  # above the 15 bps breakeven
    row = s.iloc[0]
    assert row["avg_ret_net"] < 0  # edge is gone once cost exceeds breakeven
