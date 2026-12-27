"""QUANT FORGE III — discovery kernels (causal, preregistered families).

Families (preregistered in the driver BEFORE any run):
  F1 vwap_deviation_reversion: enter against session-VWAP deviation
     only when |dev| exceeds threshold theta (grid preregistered;
     selection on inner folds only). Causal: VWAP bars<=t, execute
     next bar. Costs: quant_costs three-component model.
  F2 opening_range_breakout: breakout/breakdown of first-k-bars range
     (k preregistered), momentum following, exit at session close.
  F3 overnight_gap_fade: gap vs prior close beyond threshold ->
     fade next session open-to-close (daily bars drive the signal,
     15m bars execute the fade; WMT has both).
  F4 gamma_positioning (WMT options, unseen era): GEX proxy sign ->
     next-session direction. Testable ONLY where gamma coverage
     passes the audit gate (WMT: 61/77 sessions carry gamma).

Every kernel returns per-session net series (the independent unit
for inference) + gross/fees decomposition. Threshold grids are
PREREGISTERED; selection uses nested purged folds. Benchmarks
(buy-and-hold passive, randomized labels) are computed by the
driver for every family. Research only.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .quant_costs import bar_cost_rate, session_cost_model


def _mean(xs):
    return statistics.fmean(xs) if xs else 0.0


def _sign(x):
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)


def _sessions15m(rows):
    by = defaultdict(list)
    for r in rows:
        by[str(r[1])[:10]].append(r)
    return {d: sorted(v, key=lambda r: str(r[0])) for d, v in by.items()}


def vwap_threshold_strategy(rows15m, *, theta_bps: float, lam: float = 0.1,
                            basis_bps: float = 2.0, notional_usd: float = 1e6,
                            sessions: list[str] | None = None) -> dict:
    """F1: |close - VWAP_t|/VWAP_t > theta -> position -sign(deviation),
    held until deviation crosses back (target 0) or session ends.
    Costs per bar via quant_costs (spread proxy per session)."""
    by = _sessions15m(rows15m)
    if sessions is not None:
        by = {d: by[d] for d in sessions if d in by}
    per, tot_g = [], 0.0
    tot_fees = tot_basis = tot_spread = tot_impact = 0.0
    trades = 0
    for day in sorted(by):
        bars = by[day]
        cm = session_cost_model(bars, basis_bps=basis_bps, lam=lam, notional_usd=notional_usd)
        pv = vv = 0.0
        pos_prev = 0.0
        s_net = s_gross = 0.0
        for i, b in enumerate(bars):
            h, l, c, v = float(b[3]), float(b[4]), float(b[5]), float(b[6] or 0.0)
            pv += ((h + l + c) / 3.0) * v; vv += v
            if i == 0 or vv == 0:
                continue
            vwap = pv / vv
            dev_bps = (c - vwap) / vwap * 1e4
            if abs(dev_bps) <= theta_bps:
                target = 0.0
            else:
                target = -_sign(dev_bps)
            prev_c = float(bars[i - 1][5])
            ret = c / prev_c - 1.0 if prev_c else 0.0
            gross = pos_prev * ret
            chg = abs(target - pos_prev)
            fee = bar_cost_rate(basis_bps=cm["basis_bps"], spread_bps=cm["spread_proxy_bps"],
                                impact_bps_per_turn=cm["impact_bps_per_full_turn"],
                                position_change=chg)
            s_gross += gross; s_net += gross - fee
            tot_basis += cm["basis_bps"] / 1e4 * chg
            tot_spread += cm["spread_proxy_bps"] / 1e4 * chg
            tot_impact += cm["impact_bps_per_full_turn"] / 1e4 * chg
            if chg > 0:
                trades += 1
            pos_prev = target
        per.append({"session": day, "pnl_net": s_net, "pnl_gross": s_gross,
                    "cs_bps": cm["cs_spread_bps"], "roll_bps": cm["roll_spread_bps"]})
        tot_g += s_gross
    nets = [p["pnl_net"] for p in per]
    return {"family": "vwap_threshold", "theta_bps": theta_bps, "lambda": lam,
            "sessions": len(per), "mean_net_per_session": _mean(nets),
            "total_gross": tot_g, "total_fees": tot_basis + tot_spread + tot_impact,
            "fees_basis": tot_basis, "fees_spread": tot_spread, "fees_impact": tot_impact,
            "trades": trades, "win_rate": (sum(1 for x in nets if x > 0) / len(nets)) if nets else 0.0,
            "per_session": per}


def opening_range_strategy(rows15m, *, k_bars: int = 4, lam: float = 0.1,
                           basis_bps: float = 2.0, notional_usd: float = 1e6,
                           sessions: list[str] | None = None) -> dict:
    """F2: break above opening range (first k bars) -> long until close;
    break below -> short until close. No re-entry after exit signal
    re-cross (simple preregistered rule: enter on FIRST break only)."""
    by = _sessions15m(rows15m)
    if sessions is not None:
        by = {d: by[d] for d in sessions if d in by}
    per = []
    tot_g = tot_fees = 0.0
    trades = 0
    for day in sorted(by):
        bars = by[day]
        if len(bars) <= k_bars + 1:
            continue
        cm = session_cost_model(bars, basis_bps=basis_bps, lam=lam, notional_usd=notional_usd)
        hi = max(float(b[3]) for b in bars[:k_bars])
        lo = min(float(b[4]) for b in bars[:k_bars])
        entry_i = None; direction = 0.0; entry_px = None
        s_gross = s_fees = 0.0
        pos_prev = 0.0
        for i in range(k_bars, len(bars)):
            c = float(bars[i][5])
            target = pos_prev
            if entry_i is None:
                if c > hi:
                    direction, entry_i, entry_px = 1.0, i, c
                elif c < lo:
                    direction, entry_i, entry_px = -1.0, i, c
                target = direction if entry_i is not None else 0.0
            if i >= k_bars + 1 or entry_i is not None:
                prev_c = float(bars[i - 1][5])
                ret = c / prev_c - 1.0 if prev_c else 0.0
                # position decided at bar i-1 earns bar i return; entry
                # decided on close i earns from i+1 (causal)
                eff_pos = direction if (entry_i is not None and i > entry_i) else 0.0
                gross = eff_pos * ret
                s_gross += gross
                chg = abs(eff_pos - pos_prev)
                fee = bar_cost_rate(basis_bps=cm["basis_bps"], spread_bps=cm["spread_proxy_bps"],
                                    impact_bps_per_turn=cm["impact_bps_per_full_turn"],
                                    position_change=chg)
                s_fees += fee
                pos_prev = eff_pos
                if chg > 0:
                    trades += 1
        # forced exit at close
        if entry_i is not None:
            fee = bar_cost_rate(basis_bps=cm["basis_bps"], spread_bps=cm["spread_proxy_bps"],
                                impact_bps_per_turn=cm["impact_bps_per_full_turn"],
                                position_change=abs(direction))
            s_fees += fee; trades += 1
        per.append({"session": day, "pnl_net": s_gross - s_fees, "pnl_gross": s_gross})
        tot_g += s_gross; tot_fees += s_fees
    nets = [p["pnl_net"] for p in per]
    return {"family": "opening_range", "k_bars": k_bars, "lambda": lam,
            "sessions": len(per), "mean_net_per_session": _mean(nets),
            "total_gross": tot_g, "total_fees": tot_fees, "trades": trades,
            "win_rate": (sum(1 for x in nets if x > 0) / len(nets)) if nets else 0.0,
            "per_session": per}


def overnight_gap_fade(daily_rows, rows15m, *, theta_bps: float, lam: float = 0.1,
                       basis_bps: float = 2.0, notional_usd: float = 1e6) -> dict:
    """F3: if today's open gaps vs prior close by > theta_bps, fade the
    session (short if gap up, long if gap down), exit at close.
    Signal from daily bar t (known at open t); execution on 15m bars
    of session t from first bar. Causal by construction."""
    daily = sorted(daily_rows, key=lambda r: str(r[0]))
    by15 = _sessions15m(rows15m)
    per = []
    tot_g = tot_fees = 0.0
    trades = 0
    for i in range(1, len(daily)):
        day = str(daily[i][0])[:10]
        prev_c = float(daily[i - 1][5]); opn = float(daily[i][2])
        if prev_c <= 0 or day not in by15:
            continue
        gap_bps = (opn - prev_c) / prev_c * 1e4
        if abs(gap_bps) <= theta_bps:
            continue
        direction = -_sign(gap_bps)
        bars = by15[day]
        cm = session_cost_model(bars, basis_bps=basis_bps, lam=lam, notional_usd=notional_usd)
        first_c = float(bars[0][5]); last_c = float(bars[-1][5])
        # enter at first bar close (causal: signal known at open, first
        # executable price is first close in this bar model), exit last close
        ret = last_c / first_c - 1.0 if first_c else 0.0
        gross = direction * ret
        fee = bar_cost_rate(basis_bps=cm["basis_bps"], spread_bps=cm["spread_proxy_bps"],
                            impact_bps_per_turn=cm["impact_bps_per_full_turn"],
                            position_change=2.0)  # enter + exit = 2 turns
        per.append({"session": day, "gap_bps": gap_bps, "pnl_net": gross - fee,
                    "pnl_gross": gross})
        tot_g += gross; tot_fees += fee; trades += 2
    nets = [p["pnl_net"] for p in per]
    return {"family": "overnight_gap_fade", "theta_bps": theta_bps, "lambda": lam,
            "sessions_traded": len(per), "mean_net_per_traded_session": _mean(nets),
            "total_gross": tot_g, "total_fees": tot_fees, "trades": trades,
            "win_rate": (sum(1 for x in nets if x > 0) / len(nets)) if nets else 0.0,
            "per_session": per}
