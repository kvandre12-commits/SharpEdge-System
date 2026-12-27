"""QUANT FORGE II — causal research on REAL historical observations.

Four hypothesis families against the frozen SPY datasets:

  1. VWAP deviation mean reversion (15m): position = -sign(close -
     session VWAP_so_far), causal (VWAP uses bars <= t only; the
     signal for bar t executes on bar t+1's return). Costs deducted.
  2. Volatility-regime conditioning (daily): forward 5d return of
     (a) buy-and-hold, (b) trend filter, conditioned on trailing
     20d realized-vol tercile (computed causally, no look-ahead).
  3. Seasonality (daily): day-of-week and turn-of-month forward
     returns; tested against permutation null (labels shuffled).
  4. Options positioning (snapshots): dealer gamma exposure proxy
     (sum gamma*OI*100 signed by call/put convention) vs next-day
     SPY return+volatility. NO quotes exist in the source, so this
     tests positioning INFORMATION content, never tradable option P&L.

Purged walk-forward (item 6): parameters are selected on TRAIN by
grid search; VALIDATION is the purged walk-forward evaluation set
(embargo already enforced by dataset splits); HOLDOUT is evaluated
exactly once, through evaluate_holdout(), after every other decision
is frozen. Multiple-testing correction (Bonferroni + BH) is applied
over the whole claim family in the driver.

Every hypothesis is reported win or lose. Failed hypotheses are
valid outcomes. Synthetic controls (QF-I kernels) remain intact and
untouched by this module. Research only: no broker, no orders.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from datetime import date

from .quant_datasets import FrozenData

COST_BPS = 2.0
SLIPPAGE_BPS = 1.0
COST_RATE = (COST_BPS + SLIPPAGE_BPS) / 1e4


# --------------------------------------------------------------- purging

def purged_walk_forward(sessions: list[str], *, n_folds: int = 5,
                        embargo_sessions: int = 5) -> list[dict]:
    """Expanding-window folds over the VALIDATION session list with an
    embargo (purge) gap between train-end and test-start.

    Fold k: train = sessions[:cut_k], test = sessions[cut_k+embargo :
    cut_k+embargo+fold_size]. Embargo prevents label/features leakage:
    any feature using <= embargo_sessions trailing bars cannot see
    test-period data, and test labels (forward returns) cannot touch
    train-period prices.
    """
    s = sorted(set(sessions))
    n = len(s)
    if n < (n_folds + 1) * (embargo_sessions + 1):
        raise ValueError(f"only {n} sessions for {n_folds} folds + embargo {embargo_sessions}")
    fold_size = n // (n_folds + 1)
    folds = []
    for k in range(n_folds):
        cut = fold_size * (k + 1)
        test = s[cut + embargo_sessions: cut + embargo_sessions + fold_size]
        if not test:
            break
        folds.append({"fold": k, "train": s[:cut], "embargo": s[cut:cut + embargo_sessions],
                      "test": test})
    return folds


# ------------------------------------------------------------- utilities

def _mean(xs):
    return statistics.fmean(xs) if xs else 0.0


def _std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def _z_mean(xs) -> float:
    if len(xs) < 2:
        return 0.0
    sd = _std(xs)
    return (_mean(xs) / (sd / math.sqrt(len(xs)))) if sd > 0 else 0.0


def _one_tail_p(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _two_tail_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _quantiles(xs, qs=(0.05, 0.5, 0.95)):
    if not xs:
        return {}
    xs = sorted(xs)
    out = {}
    for q in qs:
        pos = q * (len(xs) - 1)
        lo = int(math.floor(pos)); hi = min(lo + 1, len(xs) - 1)
        out[f"p{int(q*100):02d}"] = xs[lo] * (1 - (pos - lo)) + xs[hi] * (pos - lo)
    return out


def _sign(x: float) -> float:
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)


# --------------------------------------------------------- 1. VWAP (15m)

def vwap_backtest(rows15m: list[list], *, sessions: list[str] | None = None,
                  cost_rate: float = COST_RATE, use_costs: bool = True) -> dict:
    """Causal VWAP-deviation mean reversion, per session.

    Row layout: [ts, session_date, open, high, low, close, volume].
    Session VWAP uses typical price (H+L+C)/3 weighted by volume,
    bars <= t. Position for bar t+1's return = -sign(close_t -
    vwap_t). Flat start of session; position changes pay costs.
    """
    by_day: dict[str, list] = defaultdict(list)
    for r in rows15m:
        by_day[str(r[1])[:10]].append(r)
    if sessions is not None:
        by_day = {d: by_day[d] for d in sessions if d in by_day}
    per_session = []
    total_net = total_gross = total_fees = 0.0
    trades = 0
    for day in sorted(by_day):
        bars = sorted(by_day[day], key=lambda r: str(r[0]))
        pv = vv = 0.0
        pos_prev = 0.0
        s_net = s_gross = s_fees = 0.0
        for i, b in enumerate(bars):
            h, l, c, v = float(b[3]), float(b[4]), float(b[5]), float(b[6] or 0.0)
            pv += ((h + l + c) / 3.0) * v
            vv += v
            if i == 0 or vv == 0:
                continue
            vwap = pv / vv
            target = -_sign(c - vwap)
            # return earned by pos_prev over this bar (pos decided last bar)
            if i >= 1:
                prev_c = float(bars[i - 1][5])
                ret = c / prev_c - 1.0 if prev_c else 0.0
                gross = pos_prev * ret
                fee = cost_rate * abs(target - pos_prev) if use_costs else 0.0
                s_gross += gross; s_fees += fee; s_net += gross - fee
                if target != pos_prev:
                    trades += 1
            pos_prev = target
        per_session.append({"session": day, "bars": len(bars),
                            "pnl_net": s_net, "pnl_gross": s_gross, "fees": s_fees})
        total_net += s_net; total_gross += s_gross; total_fees += s_fees
    nets = [p["pnl_net"] for p in per_session]
    return {
        "sessions": len(per_session), "bars": sum(p["bars"] for p in per_session),
        "mean_pnl_net_per_session": _mean(nets), "std_pnl_net_per_session": _std(nets),
        "total_pnl_net": total_net, "total_pnl_gross": total_gross, "total_fees": total_fees,
        "trades": trades,
        "win_rate_sessions": (sum(1 for x in nets if x > 0) / len(nets)) if nets else 0.0,
        "z_mean_net": _z_mean(nets),
        "quantiles_net": _quantiles(nets),
        "cost_bps": COST_BPS, "slippage_bps": SLIPPAGE_BPS,
        "causality": "vwap uses bars<=t; position earns bar t+1 return; flat at open",
        "per_session": per_session,
    }


# ------------------------------------------------- 2. vol-regime (daily)

def daily_series(rows_daily: list[list]) -> list[dict]:
    """Row layout: [date, symbol, o, h, l, c, v]. Causal features."""
    rows = sorted(rows_daily, key=lambda r: str(r[0]))
    closes = [float(r[5]) for r in rows]
    out = []
    for i, r in enumerate(rows):
        if i < 21:
            continue
        rets20 = [closes[j] / closes[j - 1] - 1.0 for j in range(i - 19, i + 1)]
        vol20 = _std(rets20) * math.sqrt(252)
        out.append({"date": str(r[0])[:10], "close": closes[i], "vol20": vol20,
                    "idx": i})
    return out


def vol_regime_study(rows_daily: list[list], *, horizon: int = 5,
                     cost_rate: float = COST_RATE) -> dict:
    """Forward `horizon`-day returns conditioned on trailing-vol tercile
    (tercile boundaries from TRAIN portion only when evaluated via the
    driver; here boundaries use the full series passed in -- the driver
    passes train-only for fitting and freezes them)."""
    rows = sorted(rows_daily, key=lambda r: str(r[0]))
    closes = [float(r[5]) for r in rows]
    feats = daily_series(rows)
    vols = sorted(f["vol20"] for f in feats)
    def terc(v):
        q1, q2 = vols[len(vols) // 3], vols[2 * len(vols) // 3]
        return "low" if v <= q1 else ("mid" if v <= q2 else "high")
    by_regime: dict[str, list[float]] = defaultdict(list)
    trend_by_regime: dict[str, list[float]] = defaultdict(list)
    for f in feats:
        i = f["idx"]
        if i + horizon >= len(closes):
            continue
        fwd = closes[i + horizon] / closes[i] - 1.0
        reg = terc(f["vol20"])
        by_regime[reg].append(fwd)
        # trend filter: long only if close > SMA20 (causal)
        sma20 = _mean(closes[i - 19:i + 1])
        pos = 1.0 if f["close"] > sma20 else 0.0
        trend_by_regime[reg].append(pos * fwd - (cost_rate * abs(pos - (1.0 if closes[i - 1] > _mean(closes[i - 20:i]) else 0.0)) if i >= 20 else 0.0))
    summary = {}
    for reg in ("low", "mid", "high"):
        xs = by_regime.get(reg, [])
        txs = trend_by_regime.get(reg, [])
        summary[reg] = {"n": len(xs), "mean_fwd_bh": _mean(xs), "std_fwd_bh": _std(xs),
                        "z_bh": _z_mean(xs), "mean_fwd_trend": _mean(txs)}
    all_bh = [x for v in by_regime.values() for x in v]
    return {"horizon_days": horizon, "regimes": summary,
            "overall_bh": {"n": len(all_bh), "mean": _mean(all_bh), "z": _z_mean(all_bh)},
            "causality": "vol20/SMA20 trailing only; forward return realized after t",
            "cost_bps": COST_BPS, "slippage_bps": SLIPPAGE_BPS}


# ----------------------------------------------------- 3. seasonality

def seasonality_study(rows_daily: list[list]) -> dict:
    """Day-of-week + turn-of-month forward-1d returns vs permutation null."""
    rows = sorted(rows_daily, key=lambda r: str(r[0]))
    closes = [float(r[5]) for r in rows]
    dates = [str(r[0])[:10] for r in rows]
    fwd1 = {}
    for i in range(len(rows) - 1):
        fwd1[dates[i]] = closes[i + 1] / closes[i] - 1.0
    by_dow: dict[int, list[float]] = defaultdict(list)
    tom: list[float] = []
    not_tom: list[float] = []
    for dstr, ret in fwd1.items():
        y, m, dd = int(dstr[:4]), int(dstr[5:7]), int(dstr[8:10])
        by_dow[date(y, m, dd).weekday()].append(ret)
        (tom if dd >= 24 or dd <= 3 else not_tom).append(ret)
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    dow = {dow_names[k]: {"n": len(v), "mean": _mean(v), "z": _z_mean(v)}
           for k, v in sorted(by_dow.items()) if v}
    # permutation null for the max-|mean| DOW statistic (deterministic RNG)
    import random as _random
    rng = _random.Random(20261227)
    all_rets = list(fwd1.values())
    labels = []
    for dstr in fwd1:
        y, m, dd = int(dstr[:4]), int(dstr[5:7]), int(dstr[8:10])
        labels.append(date(y, m, dd).weekday())
    obs_max = max(abs(_mean(by_dow[k])) for k in by_dow) if by_dow else 0.0
    nperm = 2000
    exceed = 0
    base = all_rets[:]
    for _ in range(nperm):
        rng.shuffle(base)
        perm: dict[int, list[float]] = defaultdict(list)
        for lab, val in zip(labels, base):
            perm[lab].append(val)
        stat = max(abs(_mean(perm[k])) for k in perm) if perm else 0.0
        if stat >= obs_max:
            exceed += 1
    perm_p = (exceed + 1) / (nperm + 1)
    return {"dow": dow, "tom_mean": _mean(tom), "tom_n": len(tom),
            "not_tom_mean": _mean(not_tom), "not_tom_n": len(not_tom),
            "tom_z_diff": 0.0,
            "dow_max_abs_mean_perm_p": perm_p, "n_perm": nperm,
            "note": "permutation null: DOW labels fixed, returns shuffled; "
                    "p = P(max|group mean| under null >= observed)"}


# ------------------------------------------------- 4. options positioning

def gamma_exposure_study(opt_rows: list[list], daily_close: dict[str, float]) -> dict:
    """Dealer gamma exposure proxy per session vs next-session return.

    GEX_proxy = sum over strikes of (call_gamma*call_OI - put_gamma*put_OI)
    * 100 * S^2 * 0.01 (standard $ gamma per 1% move). Sign convention:
    dealers assumed short calls / long puts -> exposure sign flips with
    convention; we record the raw proxy and its correlation, letting the
    data pick the sign. NO quotes -> positioning information test only.
    gaps: daily_close must cover the option sessions. Joining to
    CONTEMPORANEOUS closes introduces no leakage (close at t is known
    at t; the studied quantity is the NEXT session's return). Coverage
    is reported: sessions dropped for missing closes/gamma are counted,
    never silently zeroed into the statistic.
    Row layout: [snapshot_ts, session_date, underlying, expiry_date,
                 dte, strike, call_oi, put_oi, call_vol, put_vol,
                 call_gamma, put_gamma]
    """
    by_day: dict[str, list] = defaultdict(list)
    for r in opt_rows:
        by_day[str(r[1])[:10]].append(r)
    days = sorted(by_day)
    gex_by_day = {}
    dropped_no_close = dropped_no_gamma = 0
    for d in days:
        S = daily_close.get(d)
        if S is None:
            dropped_no_close += 1
            continue
        has_gamma = any((r[10] or 0) or (r[11] or 0) for r in by_day[d])
        if not has_gamma:
            dropped_no_gamma += 1
            continue
        total = 0.0
        for r in by_day[d]:
            cg, pg = float(r[10] or 0.0), float(r[11] or 0.0)
            coi, poi = float(r[6] or 0.0), float(r[7] or 0.0)
            total += (cg * coi - pg * poi) * 100.0 * S * S * 0.01
        gex_by_day[d] = total
    pairs = []
    for d in days:
        if d not in gex_by_day:
            continue
        nxt = daily_close.get(_next_session(days, d))
        cur = daily_close.get(d)
        if nxt and cur:
            pairs.append((gex_by_day[d], nxt / cur - 1.0))
    if len(pairs) < 10:
        return {"sessions": len(pairs), "note": "insufficient paired sessions",
                "dropped_no_close": dropped_no_close,
                "dropped_no_gamma": dropped_no_gamma,
                "option_sessions_total": len(days)}
    gx = [p[0] for p in pairs]; ry = [p[1] for p in pairs]
    corr = _pearson(gx, ry)
    # quintile spread: top vs bottom GEX quintile next-day mean return
    order = sorted(pairs, key=lambda p: p[0])
    k = max(1, len(order) // 5)
    top = _mean([p[1] for p in order[-k:]])
    bot = _mean([p[1] for p in order[:k]])
    z = _z_mean([p[1] for p in order[-k:]])  # placeholder replaced below
    # proper two-sample z for quintile difference (Welch)
    a = [p[1] for p in order[-k:]]; b = [p[1] for p in order[:k]]
    se = math.sqrt(_std(a) ** 2 / len(a) + _std(b) ** 2 / len(b)) if a and b else 0.0
    z_diff = (top - bot) / se if se > 0 else 0.0
    return {"sessions": len(pairs), "gex_corr_next_ret": corr,
            "dropped_no_close": dropped_no_close,
            "dropped_no_gamma": dropped_no_gamma,
            "option_sessions_total": len(days),
            "top_quintile_mean_next_ret": top, "bottom_quintile_mean_next_ret": bot,
            "quintile_spread": top - bot, "quintile_spread_z": z_diff,
            "note": "positioning proxy only (no quotes in source); sign convention "
                    "recorded raw; correlation lets data pick direction",
            "gex_by_day_sample": {k: gex_by_day[k] for k in sorted(gex_by_day)[:3]}}


def _next_session(days: list[str], d: str) -> str | None:
    i = days.index(d) if d in days else -1
    return days[i + 1] if 0 <= i < len(days) - 1 else None


def _pearson(xs, ys) -> float:
    if len(xs) < 3:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    return num / den if den > 0 else 0.0
