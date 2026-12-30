#!/usr/bin/env python3
"""Executable (debit-spread) expectancy for the short-side signal. MODEL, not fills.

Hard honesty up front:
* We have NO historical options prices. Every number here is a MODEL of a debit
  vertical, driven by a few STATED parameters, SWEPT (not tuned) so you see the
  whole surface instead of one flattering point.
* You trade the SIGNAL, so executable P&L uses the signal's RAW return per trade
  (its r_multiple), NOT the excess-over-baseline. The excess proved it was signal
  rather than tape; it is not what lands in the account.

Model (small-move regime, which is exactly where a ~0.1R edge lives):
    pnl_on_debit(R) = clip(alpha * R, -1.0, cap)
    net_on_debit    = pnl_on_debit(R) - friction
  where
    alpha    = return-on-debit per +1.0R favorable underlying move (leverage of a
               near-money short-dated vertical; swept).
    friction = round-trip cost as a FRACTION OF THE DEBIT (bid/ask crossing twice
               + commissions). This is the dominant, under-appreciated cost: on a
               cheap vertical the net-debit bid/ask alone is often 10-30% of the
               debit. Swept.
    cap      = max profit as a multiple of debit (payoff ceiling); minor for small
               moves.

Headline output = BREAKEVEN FRICTION = alpha * mean(signal R): the friction
fraction at which the cohort's net expectancy hits zero. Compare it to what real
verticals on these names actually cost. Measurement only; nothing tuned to green.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import LOCKED_BOUNDARY  # noqa: E402
from oos_regime_baseline import DEFAULT_ATR_WIN, load_daily_ohlc, select_window  # noqa: E402
from oos_vol_normalized import (  # noqa: E402
    attach_r_multiple,
    compute_pre_entry_atr,
    load_trades_with_entry,
)

ALPHAS = (2.0, 3.0, 4.0)
FRICTIONS = (0.05, 0.10, 0.20, 0.30)
DEFAULT_CAP = 2.0


def spread_pnl_on_debit(r: float, alpha: float, cap: float = DEFAULT_CAP) -> float:
    """Return-on-debit of the vertical for a realized R move (loss capped at -1)."""
    return max(-1.0, min(alpha * r, cap))


def net_expectancy(
    trades: list[dict[str, Any]], alpha: float, friction: float, cap: float = DEFAULT_CAP
) -> dict[str, float]:
    nets = [spread_pnl_on_debit(t["r_multiple"], alpha, cap) - friction for t in trades]
    wins = sum(1 for x in nets if x > 0)
    return {
        "n": len(nets),
        "mean_net_on_debit": sum(nets) / len(nets),
        "winrate": wins / len(nets),
    }


def breakeven_friction(mean_r: float, alpha: float) -> float:
    """Friction fraction that zeroes expectancy in the small-move regime."""
    return alpha * mean_r


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--db", default="data/spy_truth.db")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--window", default="oos", choices=["oos", "train", "all"])
    ap.add_argument("--side", default="short", choices=["short", "long", "both"])
    ap.add_argument("--win", type=int, default=DEFAULT_ATR_WIN)
    ap.add_argument("--cap", type=float, default=DEFAULT_CAP)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    trades = select_window(
        load_trades_with_entry(args.trades), args.boundary, args.window
    )
    if args.side != "both":
        trades = [t for t in trades if t["side"] == args.side]
    symbols = sorted({t.get("symbol", "") for t in trades if t.get("symbol")})
    atr_maps = {
        s: compute_pre_entry_atr(b, args.win)
        for s, b in load_daily_ohlc(args.db, symbols).items()
    }
    norm, dropped = attach_r_multiple(trades, atr_maps)
    mean_r = sum(t["r_multiple"] for t in norm) / len(norm)

    print(f"window: {args.window}   side: {args.side}   symbols: {', '.join(symbols)}")
    print(f"executable cohort: {len(norm)} trades (dropped no-ATR {dropped})")
    print(f"mean SIGNAL R (what you actually collect): {mean_r:+.4f}R\n")
    print("BREAKEVEN FRICTION (fraction of debit that zeroes the edge):")
    for a in ALPHAS:
        bf = breakeven_friction(mean_r, a)
        print(f"  alpha={a:.0f}x  ->  breakeven friction = {bf*100:+.1f}% of debit")
    print("\nnet expectancy on debit (mean return on debit / win rate), model sweep:")
    header = "  alpha \\ friction " + "".join(f"{int(f*100):>8}%" for f in FRICTIONS)
    print(header)
    for a in ALPHAS:
        cells = []
        for f in FRICTIONS:
            s = net_expectancy(norm, a, f, args.cap)
            cells.append(f"{s['mean_net_on_debit']*100:+6.1f}%")
        print(f"  {a:.0f}x            " + "".join(f"{c:>9}" for c in cells))
    print("\n(MODEL not fills. Executable uses SIGNAL R, not excess. Compare breakeven "
          "friction to real vertical bid/ask+commissions on these names. No tuning.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
