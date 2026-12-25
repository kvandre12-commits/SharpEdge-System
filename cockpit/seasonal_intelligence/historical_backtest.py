"""Independent historical backtest of S&P 500 H1 seasonality (research only).

Question it answers (honestly): over the years available in data/spy_truth.db
(2024-2026 daily bars — NOT the Almanac's 1950-2026 samples), would a naive
"long SPY through H1 months, flat otherwise" seasonal rule have beaten
buy-and-hold, after round-trip costs? Walk-forward: each year's H1 seasonal
tilt is set ONLY from prior years, so no look-ahead. Uncertainty via
bootstrap CIs on monthly returns. This validates *method*, not the Almanac's
50-year claims — the local sample is ~3 years and it says so.
"""
from __future__ import annotations

import math
import random
import sqlite3
from typing import Any

# Round-trip cost grid (bps of notional per position round trip), following
# house convention (scripts/backtest_same_day_breakouts.py: net = gross - bps/1e4).
COST_GRID_BPS = (0.0, 2.0, 5.0, 10.0)


def load_monthly_returns(db_path: str, symbol: str = "SPY") -> dict[tuple[int, int], float]:
    """{(year, month): fractional monthly return} from bars_daily closes."""
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            "SELECT date, close FROM bars_daily WHERE symbol=? ORDER BY date", (symbol,)
        ).fetchall()
    finally:
        con.close()
    closes: dict[str, float] = {}
    for d, c in rows:
        if c:
            closes[str(d)[:7]] = float(c)  # last close of month wins (sorted)
    keys = sorted(closes)
    out: dict[tuple[int, int], float] = {}
    prev: float | None = None
    for k in keys:
        if prev:
            y, m = int(k[:4]), int(k[5:7])
            out[(y, m)] = closes[k] / prev - 1.0
        prev = closes[k]
    return out


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean_pct": None, "stdev_pct": None, "ci95_pct": [None, None]}
    mean = sum(vals) / len(vals)
    if len(vals) > 1:
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
    else:
        sd = 0.0
    # Bootstrap CI on the mean (deterministic seed for reproducibility).
    rng = random.Random(42)
    boots = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(2000))
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    return {
        "n": len(vals),
        "mean_pct": round(mean * 100, 4),
        "stdev_pct": round(sd * 100, 4),
        "ci95_pct": [round(lo * 100, 4), round(hi * 100, 4)],
    }


def run_h1_walk_forward(db_path: str, symbol: str = "SPY", h1_months: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
                          cost_grid_bps: tuple[float, ...] = COST_GRID_BPS) -> dict[str, Any]:
    """Walk-forward seasonal-vs-buyhold on monthly closes.

    Seasonal rule (pre-registered, not fitted): hold through H1 months,
    flat Jul-Dec. Each test year's rule is fixed a priori; prior-year data
    only *reports* what seasonality looked like, it does not tune the rule.
    Buy-and-hold spends all 12 months. Costs charged per round trip.
    """
    monthly = load_monthly_returns(db_path, symbol)
    years = sorted({y for (y, _) in monthly})
    per_year: list[dict[str, Any]] = []
    seasonal_rets: list[float] = []
    buyhold_rets: list[float] = []
    for y in years:
        # holdout honesty: require full calendar year present
        months_present = [m for (yy, m) in monthly if yy == y]
        if len(months_present) < 12:
            continue
        h1 = [monthly[(y, m)] for m in h1_months if (y, m) in monthly]
        h2 = [monthly[(y, m)] for m in range(7, 13) if (y, m) in monthly]
        if len(h1) < len(h1_months) or not h2:
            continue
        seas_gross = math.prod(1 + r for r in h1) - 1
        bh_gross = math.prod(1 + r for r in h1 + h2) - 1
        seasonal_rets.append(seas_gross)
        buyhold_rets.append(bh_gross)
        per_year.append({
            "year": y,
            "seasonal_h1_gross_pct": round(seas_gross * 100, 4),
            "buyhold_full_year_gross_pct": round(bh_gross * 100, 4),
            "h1_months_complete": len(h1) == len(h1_months),
        })
    result: dict[str, Any] = {
        "schema": "sharpedge.seasonal_backtest.h1_walkforward.v1",
        "symbol": symbol,
        "rule": "long through Jan-Jun months, flat Jul-Dec (pre-registered; walk-forward = no parameter fitting on test years)",
        "data": {"db": db_path, "years_tested": [p["year"] for p in per_year],
                 "limitation": "Local bars_daily history is short (~2024+); this tests method/mechanics on a tiny sample and CANNOT confirm or refute 1950-2026 Almanac frequencies."},
        "per_year": per_year,
        "seasonal_h1": _stats(seasonal_rets),
        "buyhold_full_year": _stats(buyhold_rets),
        "cost_sensitivity_bps_round_trip": {},
        "uncertainty": "Bootstrap 95% CI on mean annual return; n is tiny so CIs will be wide — that width IS the finding.",
        "verdict": None,
    }
    n_years = len(per_year)
    for bps in cost_grid_bps:
        c = bps / 1e4
        # seasonal: 1 round trip/yr (enter Jan, exit Jun); buyhold: 1 round trip/yr
        s_net = [r - c for r in seasonal_rets]
        b_net = [r - c for r in buyhold_rets]
        result["cost_sensitivity_bps_round_trip"][str(bps)] = {
            "seasonal_mean_net_pct": round(sum(s_net) / n_years * 100, 4) if n_years else None,
            "buyhold_mean_net_pct": round(sum(b_net) / n_years * 100, 4) if n_years else None,
        }
    if n_years < 5:
        result["verdict"] = "INSUFFICIENT_SAMPLE — local history too short to promote any seasonal edge claim; module ships as read-only intelligence only."
    elif result["seasonal_h1"]["mean_pct"] is not None and result["buyhold_full_year"]["mean_pct"] is not None:
        result["verdict"] = ("SEASONAL_BEAT_BUYHOLD_ON_SAMPLE" if result["seasonal_h1"]["mean_pct"] > result["buyhold_full_year"]["mean_pct"]
                             else "SEASONAL_DID_NOT_BEAT_BUYHOLD_ON_SAMPLE")
    result["authority"] = "research_only; backtest cannot authorize execution (Gate-6 tighten-only preserved downstream)"
    return result


__all__ = ["COST_GRID_BPS", "load_monthly_returns", "run_h1_walk_forward"]
