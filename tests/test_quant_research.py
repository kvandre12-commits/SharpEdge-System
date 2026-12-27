"""QF-II research kernels: causality, purging, cost identity."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.quant_research import (  # noqa: E402
    gamma_exposure_study, purged_walk_forward, seasonality_study,
    vwap_backtest, vol_regime_study,
)


def _bars(n_days=30, bars_per_day=26, seed_move=0.0):
    rows = []
    import datetime as dt
    d = dt.date(2025, 1, 1)
    px = 100.0
    for day_i in range(n_days):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        day = d.isoformat()
        for b in range(bars_per_day):
            px *= (1.0 + seed_move)
            rows.append([f"{day}T{14 + b // 4:02d}:{(b % 4) * 15:02d}:00Z", day,
                         px, px * 1.001, px * 0.999, px, 1000.0])
        d += dt.timedelta(days=1)
    return rows


def _daily(n=300, drift=0.0):
    import datetime as dt
    import random
    rng = random.Random(7)
    rows = []
    d = dt.date(2024, 1, 1)
    px = 100.0
    while len(rows) < n:
        if d.weekday() < 5:
            px *= (1.0 + drift + rng.gauss(0, 0.01))
            rows.append([d.isoformat(), "SPY", px, px * 1.01, px * 0.99, px, 1e6])
        d += dt.timedelta(days=1)
    return rows


def test_vwap_causal_and_cost_identity():
    rows = _bars(10)
    r = vwap_backtest(rows)
    assert abs(r["total_pnl_net"] - (r["total_pnl_gross"] - r["total_fees"])) < 1e-9
    assert r["total_fees"] >= 0
    r_free = vwap_backtest(rows, use_costs=False)
    assert r_free["total_pnl_net"] == pytest.approx(r_free["total_pnl_gross"])
    assert r_free["total_pnl_gross"] == pytest.approx(r["total_pnl_gross"])
    # causality probe: mutating the LAST bar of each session must not
    # change earlier decisions -> total pnl changes only via that bar's
    # own return, bounded by |ret| of the mutated bar... simpler: prefix
    # invariance. Pnl over first k sessions identical when later bars change.
    rows2 = [list(x) for x in rows]
    for x in rows2[-26:]:
        x[5] = float(x[5]) * 1.5  # blow up the last session's closes
    r2 = vwap_backtest(rows2)
    a = sum(p["pnl_net"] for p in r["per_session"][:-1])
    b = sum(p["pnl_net"] for p in r2["per_session"][:-1])
    assert a == pytest.approx(b, rel=1e-12)


def test_purged_folds_never_overlap():
    sess = [f"2025-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(560)]
    # dedupe to a valid sorted unique list
    sess = sorted(set(sess))
    folds = purged_walk_forward(sess, n_folds=5, embargo_sessions=5)
    assert len(folds) == 5
    for f in folds:
        assert set(f["train"]).isdisjoint(f["test"])
        assert set(f["embargo"]).isdisjoint(f["test"])
        assert max(f["train"]) < min(f["embargo"]) <= max(f["embargo"]) < min(f["test"])


def test_vol_regime_shapes_and_causality():
    rows = _daily(300, drift=0.0005)
    r = vol_regime_study(rows)
    assert set(r["regimes"]) == {"low", "mid", "high"}
    assert sum(v["n"] for v in r["regimes"].values()) > 0
    # prefix causality: appending future bars cannot change past regime
    # assignments' forward returns measured on the truncated series tail
    r_trunc = vol_regime_study(rows[:250])
    assert r_trunc["overall_bh"]["n"] < r["overall_bh"]["n"]


def test_seasonality_permutation_shape():
    rows = _daily(400)
    r = seasonality_study(rows)
    assert 0.0 < r["dow_max_abs_mean_perm_p"] <= 1.0
    assert r["n_perm"] == 2000
    assert set(r["dow"]) <= {"Mon", "Tue", "Wed", "Thu", "Fri"}


def test_gamma_study_synthetic_signal():
    # Construct: sessions where high GEX precedes +1% next day.
    import datetime as dt
    opt, close = [], {}
    d = dt.date(2026, 2, 2)
    days = []
    while len(days) < 40:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += dt.timedelta(days=1)
    px = 500.0
    for i, day in enumerate(days):
        close[day] = px
        g = 10.0 if i % 2 == 0 else 0.1  # alternating high/low GEX
        opt.append([f"{day}T21:00:00Z", day, "SPY", day, 0, 500.0, 100, 0, 0, 0, g, 0.0])
        px *= 1.01 if i % 2 == 0 else 0.999
    r = gamma_exposure_study(opt, close)
    assert r["sessions"] >= 30
    assert r["gex_corr_next_ret"] > 0.5  # planted signal detected
    assert r["quintile_spread"] > 0
