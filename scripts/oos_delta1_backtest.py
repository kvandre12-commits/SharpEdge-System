#!/usr/bin/env python3
"""Delta-1 (underlying) expression of the short breakout edge: costs + DRAWDOWN.

The BS gate (oos_bs_executability.py) proved options destroy this edge: it is a
basis-points underlying move and options charge %-of-premium + theta. Delta-1
(short shares / inverse ETF / micro futures) charges friction in BPS and zero
theta, so the mean survives. But a positive MEAN is not a tradeable strategy --
a thin high-turnover edge lives or dies on CONSISTENCY. This reports the things
the mean hides: Sharpe, max drawdown, win rate, profit factor, worst day.

Cost model (honest for a SAME-SESSION delta-1 short on liquid names):
* round-trip friction = bid/ask + slippage, in BPS, SWEPT (1/2/3/5). On SPY/NVDA/
  WMT shares or MES/SH/SQQQ this is ~1-2 bps realistically; 5 is a stress case.
* borrow/financing ~ 0: the position is intraday only (no overnight), so share
  borrow and ETF expense drag do not accrue. Stated, not swept.

Equity is compounded per SESSION: a day's book return is the equal-weight mean of
that day's trade nets (session clustering handled, not pretended away). MODEL on
backtest returns, not live fills -- the next gate is paper slippage.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import LOCKED_BOUNDARY  # noqa: E402
from oos_regime_baseline import select_window  # noqa: E402
from oos_vol_normalized import load_trades_with_entry  # noqa: E402

FRICTION_BPS = (1, 2, 3, 5)


def session_returns(trades: list[dict], friction_bps: float) -> list[tuple[str, float]]:
    """Per-session equal-weight book return after friction, sorted by date."""
    cost = friction_bps / 1e4
    by_day: dict[str, list[float]] = defaultdict(list)
    for t in trades:
        by_day[t["date"]].append(t["ret"] - cost)
    return [(d, sum(v) / len(v)) for d, v in sorted(by_day.items())]


def equity_and_drawdown(day_rets: list[float]) -> tuple[list[float], float]:
    """Compounded equity curve (start 1.0) and max drawdown fraction."""
    eq = [1.0]
    for r in day_rets:
        eq.append(eq[-1] * (1.0 + r))
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    return eq, mdd


def stats(trades: list[dict], friction_bps: float) -> dict[str, float]:
    sess = session_returns(trades, friction_bps)
    day_rets = [r for _, r in sess]
    eq, mdd = equity_and_drawdown(day_rets)

    n_days = len(day_rets)
    mean_d = sum(day_rets) / n_days
    var_d = sum((r - mean_d) ** 2 for r in day_rets) / n_days
    std_d = math.sqrt(var_d)
    sharpe = (mean_d / std_d) * math.sqrt(252) if std_d > 0 else float("nan")

    per_trade = [t["ret"] - friction_bps / 1e4 for t in trades]
    wins = [x for x in per_trade if x > 0]
    losses = [x for x in per_trade if x < 0]
    pf = (sum(wins) / -sum(losses)) if losses else float("inf")

    return {
        "n_trades": len(trades),
        "n_sessions": n_days,
        "mean_trade_bps": (sum(per_trade) / len(per_trade)) * 1e4,
        "trade_winrate": len(wins) / len(per_trade),
        "profit_factor": pf,
        "total_return_pct": (eq[-1] - 1.0) * 100,
        "sharpe_ann": sharpe,
        "max_drawdown_pct": mdd * 100,
        "worst_day_bps": min(day_rets) * 1e4,
        "best_day_bps": max(day_rets) * 1e4,
    }


def print_window(name: str, trades: list[dict]) -> None:
    print(f"\n=== {name}  (short, delta-1, same-session) ===")
    print(f"  {'fric':>5} {'mean/trade':>11} {'win%':>6} {'PF':>5} "
          f"{'totRet%':>8} {'Sharpe':>7} {'maxDD%':>7} {'worstDay':>9}")
    for fb in FRICTION_BPS:
        s = stats(trades, fb)
        print(f"  {fb:>3}bp {s['mean_trade_bps']:>+9.1f}bp "
              f"{s['trade_winrate']*100:>5.1f}% {s['profit_factor']:>5.2f} "
              f"{s['total_return_pct']:>+7.1f}% {s['sharpe_ann']:>7.2f} "
              f"{s['max_drawdown_pct']:>6.1f}% {s['worst_day_bps']:>+7.1f}bp")
    s = stats(trades, 2)
    print(f"  (@2bp: {s['n_trades']} trades over {s['n_sessions']} sessions)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--side", default="short", choices=["short", "long", "both"])
    args = ap.parse_args()

    allt = load_trades_with_entry(args.trades)
    for window in ("train", "oos"):
        w = select_window(allt, args.boundary, window)
        if args.side != "both":
            w = [t for t in w if t["side"] == args.side]
        print_window(window.upper(), w)

    print("\nRead: a thin edge is tradeable only if Sharpe is respectable AND max")
    print("drawdown is survivable at your size. Mean/trade being green is necessary,")
    print("not sufficient. @2bp is the realistic liquid-name cost; 5bp is the stress")
    print("case. MODEL on backtest returns; live slippage is the remaining gate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
