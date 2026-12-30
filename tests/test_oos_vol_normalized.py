"""Tests for volatility-normalized OOS expectancy.

The sharp edges: ATR must not peek at the entry day, the R-multiple math must be
correct, and the bootstrap must resample SESSIONS (not iid trades).
"""

from __future__ import annotations

from scripts.oos_vol_normalized import (
    attach_r_multiple,
    cluster_bootstrap_ci,
    compute_pre_entry_atr,
)


def _bars(ranges):
    """Build daily bars with given high-low ranges, close flat at 100."""
    out = []
    for i, rng in enumerate(ranges):
        out.append(
            {"date": f"2026-01-{i + 1:02d}", "high": 100 + rng, "low": 100, "close": 100}
        )
    return out


def test_atr_excludes_entry_day_range():
    # 6 calm days (range 1), then a huge-range day. ATR FOR the huge day must be
    # computed from the calm prior days only -> ~1, not inflated by its own range.
    bars = _bars([1, 1, 1, 1, 1, 1, 50])
    atr = compute_pre_entry_atr(bars, win=5)
    huge_day = bars[-1]["date"]
    assert huge_day in atr
    assert atr[huge_day] < 2.0  # the 50-range entry day did NOT leak in


def test_atr_needs_minimum_history():
    bars = _bars([1, 1])  # too few days for min_periods
    atr = compute_pre_entry_atr(bars, win=20)
    assert atr == {}  # nothing qualifies


def test_r_multiple_normalizes_by_atr():
    atr_maps = {"SPY": {"2026-02-02": 2.0}}
    trades = [
        {"date": "2026-02-02", "side": "long", "symbol": "SPY",
         "ret": 0.01, "entry": 100.0},  # $1 move / 2.0 ATR = 0.5R
    ]
    kept, dropped = attach_r_multiple(trades, atr_maps)
    assert dropped == 0
    assert abs(kept[0]["r_multiple"] - 0.5) < 1e-9


def test_r_multiple_drops_trades_without_atr():
    trades = [{"date": "2026-02-02", "side": "long", "symbol": "SPY",
               "ret": 0.01, "entry": 100.0}]
    kept, dropped = attach_r_multiple(trades, {"SPY": {}})
    assert kept == [] and dropped == 1


def test_cluster_bootstrap_single_session_has_zero_width():
    # All trades in ONE session: resampling sessions must return the same set
    # every time -> degenerate CI. This proves it clusters by session, not iid.
    trades = [
        {"date": "2026-02-02", "r_multiple": 0.5},
        {"date": "2026-02-02", "r_multiple": -1.5},
        {"date": "2026-02-02", "r_multiple": 2.0},
    ]
    mean, lo, hi, nclus = cluster_bootstrap_ci(trades)
    assert nclus == 1
    assert lo == hi == mean  # no between-session variation to sample


def test_cluster_bootstrap_is_deterministic():
    trades = [
        {"date": "2026-02-02", "r_multiple": 0.5},
        {"date": "2026-02-03", "r_multiple": -0.2},
        {"date": "2026-02-04", "r_multiple": 1.1},
    ]
    a = cluster_bootstrap_ci(trades)
    b = cluster_bootstrap_ci(trades)
    assert a == b
    assert a[1] <= a[0] <= a[2]
