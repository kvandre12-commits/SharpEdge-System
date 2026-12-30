#!/usr/bin/env python3
"""Executability with alpha & theta GROUNDED in Black-Scholes, not hand-stated.

oos_friction_structures.py stated alpha (leverage) as a number. This reprices it
from first principles: an ATM option's leverage is alpha = |delta| * ATR / premium
and its decay is theta / premium -- both computed via BS from {spot, vol, DTE}.

The punchline you must see coming: a long option's premium is LARGE relative to a
1-ATR move, so real ATM leverage is ~0.5-0.6x per R at a weekly DTE, NOT the ~2.5x
that was stated. Both alpha and theta/premium are ~vol-INDEPENDENT (premium ~ S*sig
*sqrt(T), ATR ~ S*sig/sqrt(252)), so the ratios barely move whether it's calm SPY
or wild NVDA -- this script prints them per name to show that.

We sweep DTE because it is the real knob: alpha ~ 1/sqrt(DTE) (longer = less
levered) while theta ~ 1/(2*DTE) (longer = slower bleed). Then net expectancy on
the ACTUAL cohort R distribution, per window, tells you if anything clears.

Honest limits: current-regime vol (not per-trade-date) sets the RATIOS, which are
vol-independent so this is fine; friction bid/ask is still stated (no quotes in
repo) and swept; same-session hold is a fraction of one day's theta. MODEL, not
fills.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bs_option_model import bs_delta, bs_price, bs_theta_per_day  # noqa: E402
from oos_harness import LOCKED_BOUNDARY  # noqa: E402
from oos_regime_baseline import DEFAULT_ATR_WIN, load_daily_ohlc, select_window  # noqa: E402
from oos_vol_normalized import (  # noqa: E402
    attach_r_multiple,
    compute_pre_entry_atr,
    load_trades_with_entry,
)

RATE = 0.04
DTES = (1, 2, 5, 10, 21, 45)
HOLD_FRACTIONS = (0.25, 0.5, 1.0)
HALF_SPREADS = (0.03, 0.08)  # $ conceded per leg at mid; single put = 1 leg


def realized_vol_spot_atr(db: str, sym: str, win: int = 20) -> tuple[float, float, float]:
    """(annualized realized vol, latest spot, latest ATR) from recent daily bars."""
    con = sqlite3.connect(db)
    try:
        rows = list(
            con.execute(
                "SELECT high, low, close FROM bars_daily WHERE symbol=? "
                "ORDER BY date DESC LIMIT ?",
                (sym, win * 3),
            )
        )[::-1]
    finally:
        con.close()
    closes = [r[2] for r in rows]
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    mean = sum(rets[-win:]) / len(rets[-win:])
    var = sum((x - mean) ** 2 for x in rets[-win:]) / len(rets[-win:])
    vol = math.sqrt(var) * math.sqrt(252)
    trs = [
        max(rows[i][0] - rows[i][1], abs(rows[i][0] - rows[i - 1][2]),
            abs(rows[i][1] - rows[i - 1][2]))
        for i in range(1, len(rows))
    ]
    atr = sum(trs[-win:]) / win
    return vol, closes[-1], atr


def bs_alpha_theta(
    s: float, sigma: float, atr: float, dte: int
) -> tuple[float, float, float]:
    """Return (premium, alpha_per_R, theta_frac_per_day) for an ATM put."""
    t = dte / 252.0
    k = s  # ATM
    prem = bs_price(s, k, t, RATE, sigma, "put")
    delta = abs(bs_delta(s, k, t, RATE, sigma, "put"))
    alpha = delta * atr / prem           # local return-on-debit per +1R move
    theta_frac = bs_theta_per_day(s, k, t, RATE, sigma, "put") / prem
    return prem, alpha, theta_frac


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--db", default="data/spy_truth.db")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--side", default="short", choices=["short", "long", "both"])
    ap.add_argument("--win", type=int, default=DEFAULT_ATR_WIN)
    args = ap.parse_args()

    # Cohort R per window.
    all_trades = load_trades_with_entry(args.trades)
    symbols = sorted({t.get("symbol", "") for t in all_trades if t.get("symbol")})
    atr_maps = {
        s: compute_pre_entry_atr(b, args.win)
        for s, b in load_daily_ohlc(args.db, symbols).items()
    }
    calib = {s: realized_vol_spot_atr(args.db, s, args.win) for s in symbols}

    print("Per-name BS calibration (shows alpha & theta/prem are ~vol-independent):")
    print(f"  {'sym':<5}{'vol':>7}{'spot':>9}{'ATR':>8}   " +
          "  ".join(f"a@{d}d/th@{d}d" for d in (2, 5, 21)))
    for s in symbols:
        vol, spot, atr = calib[s]
        cells = []
        for d in (2, 5, 21):
            _, a, th = bs_alpha_theta(spot, vol, atr, d)
            cells.append(f"{a:.2f}/{th*100:.0f}%")
        print(f"  {s:<5}{vol*100:>6.0f}%{spot:>9.1f}{atr:>8.2f}   " +
              "    ".join(f"{c:>9}" for c in cells))

    def cohort_r(window: str) -> list[dict]:
        tr = select_window(all_trades, args.boundary, window)
        if args.side != "both":
            tr = [t for t in tr if t["side"] == args.side]
        norm, _ = attach_r_multiple(tr, atr_maps)
        return norm

    for window in ("train", "oos"):
        norm = cohort_r(window)
        mean_r = sum(t["r_multiple"] for t in norm) / len(norm)
        print(f"\n=== {window.upper()}  (single ATM long put, n={len(norm)}, "
              f"mean R {mean_r:+.4f}) ===")
        print("net% on debit after BS alpha + friction(swept) + same-session theta:")
        head = f"  {'DTE':>4}{'alpha':>7}{'theta/d':>8}"
        head += "".join(f"{('hs$'+str(h)):>9}" for h in HALF_SPREADS)
        print(head + "   (@ hold=0.5 session)")
        for dte in DTES:
            # Per-trade option return uses that symbol's BS alpha/theta.
            params = {
                s: bs_alpha_theta(calib[s][1], calib[s][0], calib[s][2], dte)
                for s in symbols
            }
            a_disp = sum(params[s][1] for s in symbols) / len(symbols)
            th_disp = sum(params[s][2] for s in symbols) / len(symbols)
            row = f"  {dte:>4}{a_disp:>7.2f}{th_disp*100:>7.0f}%"
            for hs in HALF_SPREADS:
                nets = []
                for t in norm:
                    prem, a, th = params[t["symbol"]]
                    gross = a * t["r_multiple"]          # single leg, no cap, small move
                    fric = hs / prem                      # 1 leg crossed
                    nets.append(gross - fric - th * 0.5)  # hold = 0.5 session
                mean_net = sum(nets) / len(nets)
                flag = "+" if mean_net > 0 else "-"
                row += f"{flag}{mean_net*100:>7.1f}%"
            print(row)

    print("\nRead: alpha is GROUNDED in BS now (~0.5x per R at a weekly, not 2.5x).")
    print("A cell is executable only if POSITIVE. If train is red across every DTE,")
    print("the thin underlying edge does NOT survive honest option leverage+decay,")
    print("and the earlier +25% was an artifact of an inflated stated alpha.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
