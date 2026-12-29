"""Tests for the out-of-sample judgment harness.

The harness decides whether an edge claim is permitted, so its own mechanics
(split, rank stat, power gate, tamper hash) must be pinned.
"""

from __future__ import annotations

from scripts.oos_harness import (
    evaluate,
    grade_rank_test,
    net,
    drawer_hash,
    per_grade_expectancy,
    spearman,
    split_by_date,
)


def _t(date, grade, ret, side="long"):
    return {"date": date, "side": side, "ret": ret, "grade": grade}


def _monotonic(n_each=20):
    """Grade strictly predicts return: 2<3<4. All dates in the test window."""
    rows = []
    for i in range(n_each):
        d = f"2026-02-{(i % 27) + 1:02d}"
        rows.append(_t(d, 2, -0.001))
        rows.append(_t(d, 3, 0.0))
        rows.append(_t(d, 4, +0.001))
    return rows


def _no_relation(n=60):
    """Return depends on parity (i%2); grade on i%3 -> independent."""
    rows = []
    for i in range(n):
        d = f"2026-02-{(i % 27) + 1:02d}"
        rows.append(_t(d, 2 + (i % 3), 0.001 if i % 2 == 0 else -0.001))
    return rows


def test_split_is_time_based():
    trades = [_t("2025-12-31", 2, 0.0), _t("2026-01-01", 3, 0.0), _t("2026-06-01", 4, 0.0)]
    train, test = split_by_date(trades, "2026-01-01")
    assert [t["date"] for t in train] == ["2025-12-31"]
    assert [t["date"] for t in test] == ["2026-01-01", "2026-06-01"]


def test_net_applies_cost():
    assert abs(net(_t("2026-02-01", 2, 0.002), 10.0) - 0.001) < 1e-12


def test_spearman_perfect_monotonic():
    xs = [1, 2, 3, 4, 5]
    ys = [10, 20, 30, 40, 50]
    assert abs(spearman(xs, ys) - 1.0) < 1e-9
    assert abs(spearman(xs, ys[::-1]) + 1.0) < 1e-9


def test_grade_rank_detects_real_ranking():
    res = grade_rank_test(_monotonic(), cost_bps=0.0)
    assert res["rho"] > 0.9
    assert res["p_value"] < 0.05


def test_per_grade_expectancy_counts():
    stats = per_grade_expectancy(_monotonic(n_each=5), cost_bps=0.0)
    assert stats[2]["n"] == 5 and stats[4]["n"] == 5
    assert stats[4]["mean_net_ret"] > stats[2]["mean_net_ret"]


def test_power_gate_blocks_small_test_set():
    # Default min_test_n=200; a handful of test trades must be refused.
    res = evaluate(_monotonic(n_each=3))  # 9 test trades
    assert res["verdict"] == "INSUFFICIENT_DATA"
    assert res["needed_more_trades"] == 200 - res["test_n"]


def test_verdict_grade_ranks_when_powered_and_monotonic():
    res = evaluate(_monotonic(n_each=20), min_test_n=30)
    assert res["verdict"] == "GRADE_RANKS_RETURNS"
    assert res["spearman_rho"] > 0.9


def test_verdict_no_rank_when_independent():
    res = evaluate(_no_relation(60), min_test_n=30)
    assert res["verdict"] == "NO_VALIDATED_RANK"


def test_drawer_hash_is_tamper_evident():
    a = _monotonic(n_each=5)
    b = _monotonic(n_each=5)
    assert drawer_hash(a) == drawer_hash(b)
    b[0]["ret"] += 0.0001  # one altered row
    assert drawer_hash(a) != drawer_hash(b)
