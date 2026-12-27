"""QF-III governance + costs + discovery kernel tests."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.quant_audit import coverage_gate  # noqa: E402
from cockpit.quant_costs import (  # noqa: E402
    bar_cost_rate, corwin_schultz_spread_bps, roll_spread_bps, session_cost_model,
)
from cockpit.quant_discovery import (  # noqa: E402
    opening_range_strategy, overnight_gap_fade, vwap_threshold_strategy,
)
from cockpit.quant_governance import (  # noqa: E402
    HypothesisRegistry, assert_discovery_legal, assert_selection_legal,
    bh_fdr, buy_and_hold, fdr_family, nested_purged_folds, randomized_null_test,
    spec_hash,
)


def _bars15(n_days=20, bars=26, drift=0.0, seed=3):
    import random
    rng = random.Random(seed)
    rows = []
    import datetime as dt
    d = dt.date(2026, 5, 27)
    px = 100.0
    for _ in range(n_days):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        day = d.isoformat()
        for b in range(bars):
            px *= (1.0 + drift + rng.gauss(0, 0.001))
            rows.append([f"{day}T{14 + b // 4:02d}:{(b % 4) * 15:02d}:00Z", day,
                         px, px * 1.002, px * 0.998, px, 5000.0])
        d += dt.timedelta(days=1)
    return rows


def _daily_gap(n=40):
    import datetime as dt
    rows = []
    d = dt.date(2026, 5, 27)
    px = 100.0
    for i in range(n):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        gap = 0.004 if i % 3 == 0 else 0.0005
        opn = px * (1 + gap)
        cls = opn * 0.999
        rows.append([d.isoformat(), "WMT", opn, cls * 1.005, cls * 0.995, cls, 1e6])
        px = cls
        d += dt.timedelta(days=1)
    return rows


def test_spec_hash_stable_and_sensitive():
    s = {"a": 1, "b": [1, 2]}
    assert spec_hash(s) == spec_hash(dict(s))
    assert spec_hash(s) != spec_hash({"a": 2, "b": [1, 2]})


def test_consumed_holdout_firewall():
    with pytest.raises(PermissionError):
        assert_discovery_legal("5289537286e1171ddeadbeef", "discovery")
    with pytest.raises(PermissionError):
        assert_discovery_legal("5289537286e1171ddeadbeef", "tuning")
    # replication purpose on consumed data: allowed only as read-back of
    # the already-consumed evaluation (not discovery) -- still refused
    # for selection; plain descriptive read passes the firewall.
    assert_discovery_legal("5289537286e1171ddeadbeef", "descriptive_readback")
    assert_discovery_legal("abcdef0123456789", "discovery")


def test_bh_fdr_known_values():
    adj = bh_fdr([0.001, 0.01, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.004)
    assert adj[1] == pytest.approx(0.02)
    assert adj[3] == pytest.approx(0.20)
    fam = fdr_family({"a": 0.001, "b": 0.5}, q=0.10)
    assert fam["supported_bh"] == ["a"]
    assert fam["bonferroni"]["a"] == pytest.approx(0.002)


def test_registry_chain_and_verdicts(tmp_path):
    reg = HypothesisRegistry(tmp_path / "reg.jsonl")
    reg.append({"hypothesis_id": "H1", "verdict": "REJECTED", "p_adj": 0.9})
    reg.append({"hypothesis_id": "H2", "verdict": "UNTESTABLE", "reason": "coverage"})
    rep = reg.verify_chain()
    assert rep["ok"], rep["problems"]
    assert reg.verdict_of("H1")["verdict"] == "REJECTED"
    # tamper detection
    lines = (tmp_path / "reg.jsonl").read_text().splitlines()
    lines[0] = lines[0].replace("REJECTED", "SUPPORTED")
    (tmp_path / "reg.jsonl").write_text("\n".join(lines) + "\n")
    assert not HypothesisRegistry(tmp_path / "reg.jsonl").verify_chain()["ok"]


def test_nested_purge_and_selection_guard():
    import datetime as dt
    sess = []
    d = dt.date(2026, 1, 1)
    while len(sess) < 300:
        if d.weekday() < 5:
            sess.append(d.isoformat())
        d += dt.timedelta(days=1)
    folds = nested_purged_folds(sess, outer_folds=3, embargo=5)
    for f in folds:
        assert_selection_legal(f["train"], f["test"])  # must not raise
    with pytest.raises(PermissionError):
        assert_selection_legal(["2026-06-01"], ["2026-06-01", "2026-06-02"])


def test_cost_estimators_sane():
    # liquid-looking bars: spreads small but >= 0
    rows = _bars15(3)
    one = [r for r in rows if r[1] == rows[0][1]]
    cm = session_cost_model(one)
    assert 0.0 <= cm["cs_spread_bps"] <= 50.0
    assert 0.0 <= cm["roll_spread_bps"] <= 50.0
    assert cm["spread_proxy_bps"] >= 0
    # zero-volatility degenerate input -> 0 spread, no crash
    flat = [[r[0], r[1], 100.0, 100.0, 100.0, 100.0, 1000.0] for r in one]
    assert corwin_schultz_spread_bps([100.0] * 5, [100.0] * 5) == 0.0
    assert roll_spread_bps([100.0] * 5) == 0.0
    # impact grows with lambda and shrinks with session volume
    cm0 = session_cost_model(one, lam=0.0)
    cm5 = session_cost_model(one, lam=0.5)
    assert cm0["impact_bps_per_full_turn"] == 0.0
    assert cm5["impact_bps_per_full_turn"] > 0
    assert bar_cost_rate(basis_bps=2, spread_bps=3, impact_bps_per_turn=0,
                         position_change=2.0) == pytest.approx(10 / 1e4)


def test_discovery_kernels_causal_and_costed():
    rows = _bars15(20)
    r = vwap_threshold_strategy(rows, theta_bps=5.0)
    assert r["sessions"] == 20
    assert r["total_fees"] >= r["fees_basis"] > 0
    assert abs(r["total_gross"] - r["total_fees"] -
               sum(p["pnl_net"] for p in r["per_session"])) < 1e-9
    # prefix causality: last-session mutation leaves earlier sessions intact
    rows2 = [list(x) for x in rows]
    last_day = rows2[-1][1]
    for x in rows2:
        if x[1] == last_day:
            x[5] = float(x[5]) * 1.3
    r2 = vwap_threshold_strategy(rows2, theta_bps=5.0)
    a = [p["pnl_net"] for p in r["per_session"] if p["session"] != last_day]
    b = [p["pnl_net"] for p in r2["per_session"] if p["session"] != last_day]
    assert a == pytest.approx(b, rel=1e-12)
    o = opening_range_strategy(rows, k_bars=4)
    assert o["sessions"] > 0 and o["total_fees"] >= 0
    daily = _daily_gap(40)
    g = overnight_gap_fade(daily, _bars15(40), theta_bps=20.0)
    assert g["sessions_traded"] >= 5
    assert g["total_fees"] > 0


def test_benchmarks():
    import datetime as dt
    rows = []
    d = dt.date(2026, 1, 1)
    px = 100.0
    for i in range(50):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        px *= 1.001
        rows.append([d.isoformat(), "SPY", px, px, px, px, 1e6])
        d += dt.timedelta(days=1)
    bh = buy_and_hold(rows)
    # first close already includes one drift step (100*1.001), so the
    # buy-and-hold return over the window is 1.001^49 - 1
    assert bh["total_return"] == pytest.approx(1.001**49 - 1.0, rel=1e-9)
    # randomized null: planted group difference must get small perm p
    labels = ["a"] * 20 + ["b"] * 20
    values = [1.0] * 20 + [2.0] * 20
    def stat(labs, vals):
        a = [v for l, v in zip(labs, vals) if l == "a"]
        b = [v for l, v in zip(labs, vals) if l == "b"]
        return abs(sum(b) / len(b) - sum(a) / len(a))
    res = randomized_null_test(stat, labels, values, n_perm=500)
    assert res["observed"] == pytest.approx(1.0)
    assert res["perm_p"] <= 0.01


def test_coverage_gate_logic():
    audit = {"sessions": 10,
             "weekday_gaps": {"expected_weekdays": 100, "missing_weekdays": 5},
             "null_rates": {"call_gamma": {"null_rate": 0.9}}}
    assert coverage_gate(audit, required_sessions=50)["testable"] is False
    assert coverage_gate(audit, required_sessions=5,
                         max_null_rate={"call_gamma": 0.95})["testable"] is True
    assert coverage_gate(audit, required_sessions=5,
                         max_null_rate={"call_gamma": 0.5})["testable"] is False
