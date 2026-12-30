"""Tests for the OOS expectancy harness."""

from __future__ import annotations

from scripts.oos_expectancy import (
    bootstrap_mean_ci,
    evaluate_expectancy,
    expectancy,
)


def _t(date, ret, symbol="SPY", side="long"):
    return {"date": date, "ret": ret, "symbol": symbol, "side": side,
            "grade": 2}


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    vals = [0.001, 0.002, 0.0, 0.003, -0.001]
    m1, lo1, hi1 = bootstrap_mean_ci(vals)
    m2, lo2, hi2 = bootstrap_mean_ci(vals)
    assert (m1, lo1, hi1) == (m2, lo2, hi2)  # deterministic seed
    assert lo1 <= m1 <= hi1


def test_expectancy_flags_clear_positive():
    # Tight, strongly positive sample -> CI low should clear 0.
    trades = [_t("2026-02-01", 0.01) for _ in range(300)]
    s = expectancy(trades, cost_bps=0.0)
    assert s["positive"] is True
    assert s["breakeven_bps"] == 100.0  # 0.01 -> 100 bps


def test_expectancy_cost_can_flip_positive_to_not():
    trades = [_t("2026-02-01", 0.0005) for _ in range(300)]  # 5 bps gross
    assert expectancy(trades, cost_bps=0.0)["positive"] is True
    # 10 bps round-trip cost exceeds the 5 bps edge -> net negative.
    assert expectancy(trades, cost_bps=10.0)["positive"] is False


def test_power_gate_blocks_small_test_set():
    trades = [_t("2026-02-01", 0.01) for _ in range(10)]
    r = evaluate_expectancy(trades)  # default min 200
    assert r["verdict"] == "INSUFFICIENT_DATA"
    assert r["needed_more_trades"] == 190


def test_per_symbol_breakdown_isolates_contributors():
    trades = (
        [_t("2026-02-01", 0.02, symbol="NVDA") for _ in range(150)]
        + [_t("2026-02-01", -0.001, symbol="SPY") for _ in range(150)]
    )
    r = evaluate_expectancy(trades, min_test_n=50)
    assert r["by_symbol"]["NVDA"]["mean_net_ret"] > 0
    assert r["by_symbol"]["SPY"]["mean_net_ret"] < 0
    # Overall is dragged positive by the high-vol NVDA leg -> the breakdown is
    # exactly what exposes that domination.
    assert r["verdict"] in {"EDGE_POSITIVE", "NO_EDGE"}
