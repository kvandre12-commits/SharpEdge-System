"""Tests for the regime-matched unconditional baseline."""

from __future__ import annotations

from scripts.oos_regime_baseline import (
    attach_excess,
    build_unconditional,
    select_window,
)


def test_select_window_partitions_train_and_oos():
    trades = [
        {"date": "2025-06-01"},
        {"date": "2026-01-01"},
        {"date": "2026-09-01"},
    ]
    b = "2026-01-01"
    assert [t["date"] for t in select_window(trades, b, "train")] == ["2025-06-01"]
    assert len(select_window(trades, b, "oos")) == 2
    assert len(select_window(trades, b, "all")) == 3


def _bars(symbol, rows):
    # rows: list of (date, open, close); high/low padded around.
    return [
        {"date": d, "open": o, "high": max(o, c) + 1, "low": min(o, c) - 1, "close": c}
        for d, o, c in rows
    ]


def test_baseline_excludes_signal_days_and_matches_regime():
    bars = {
        "SPY": _bars(
            "SPY",
            [
                ("2026-01-02", 100, 101),  # long move +1
                ("2026-01-03", 100, 98),   # long move -2
                ("2026-01-04", 100, 99),   # long move -1  (will be signal day)
            ],
        )
    }
    atr_maps = {"SPY": {"2026-01-02": 1.0, "2026-01-03": 1.0, "2026-01-04": 1.0}}
    regime = {"2026-01-02": "mid", "2026-01-03": "mid", "2026-01-04": "mid"}
    signal_days = {("SPY", "2026-01-04", "long")}  # exclude this long day
    base = build_unconditional(bars, atr_maps, regime, signal_days)
    # long baseline in 'mid' uses only days 02 (+1R) and 03 (-2R) -> mean -0.5R
    assert base[("SPY", "long", "mid")]["n"] == 2
    assert abs(base[("SPY", "long", "mid")]["mean_R"] - (-0.5)) < 1e-9
    # short baseline uses negated moves for the non-signal SHORT days (all 3,
    # since only the LONG side of 01-04 was a signal): -1, +2, +1 -> mean +0.667
    assert base[("SPY", "short", "mid")]["n"] == 3


def test_attach_excess_subtracts_matched_baseline():
    baseline = {("SPY", "short", "mid"): {"mean_R": 0.2, "n": 50}}
    regime = {"2026-02-02": "mid"}
    sig = [{"symbol": "SPY", "date": "2026-02-02", "side": "short",
            "r_multiple": 0.5}]
    kept, skipped = attach_excess(sig, baseline, regime)
    assert skipped == 0
    assert abs(kept[0]["excess"] - 0.3) < 1e-9  # 0.5 - 0.2
    assert kept[0]["baseline_R"] == 0.2


def test_attach_excess_skips_when_no_matched_baseline():
    sig = [{"symbol": "NVDA", "date": "2026-02-02", "side": "short",
            "r_multiple": 0.5}]
    # regime known but no baseline stratum for NVDA/short/high
    kept, skipped = attach_excess(sig, {}, {"2026-02-02": "high"})
    assert kept == [] and skipped == 1


def test_attach_excess_skips_when_regime_unknown():
    sig = [{"symbol": "SPY", "date": "2026-02-02", "side": "short",
            "r_multiple": 0.5}]
    kept, skipped = attach_excess(sig, {}, {})  # date not in regime map
    assert kept == [] and skipped == 1
