#!/usr/bin/env python3
"""Last stone: can the gap-down CONTINUATION be traded with an honest entry?

The entry-realism audit showed the breakout short's edge lived entirely in
gap-down days whose profit is the OVERNIGHT gap -- uncapturable by a same-day
break entry. This asks the only remaining question: if you instead SHORT THE
OPEN on confirmed gap-downs and cover at the CLOSE (both honestly fillable:
market-on-open, market-on-close), is there residual open->close continuation?

Scoped to THIS signal's short trades that gapped through prev_low (keeps the
signal's selection context). Pre-registered expectation: DEAD in train (earlier
inference ~-27 bps open->close), maybe thin-positive OOS. Measurement only; no
tuning. If train is clearly negative, the stone is closed and the idea is dead.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import LOCKED_BOUNDARY  # noqa: E402
from oos_regime_baseline import select_window  # noqa: E402
from oos_vol_normalized import load_trades_with_entry  # noqa: E402

FRICTION_BPS = (1, 2, 5)


def open_close(con: sqlite3.Connection, sym: str, date: str) -> tuple[float, float] | None:
    r = con.execute(
        "SELECT open, close FROM bars_daily WHERE symbol=? AND date=?", (sym, date)
    ).fetchone()
    return (float(r[0]), float(r[1])) if r else None


def sharpe_dd(day_rets: list[float]) -> tuple[float, float]:
    n = len(day_rets)
    mean = sum(day_rets) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in day_rets) / n)
    sharpe = (mean / std) * math.sqrt(252) if std > 0 else float("nan")
    eq, peak, mdd = 1.0, 1.0, 0.0
    for r in day_rets:
        eq *= 1 + r
        peak = max(peak, eq)
        mdd = max(mdd, (peak - eq) / peak)
    return sharpe, mdd * 100


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--db", default="data/spy_truth.db")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    args = ap.parse_args()
    con = sqlite3.connect(args.db)
    allt = load_trades_with_entry(args.trades)

    for window in ("train", "oos"):
        w = [t for t in select_window(allt, args.boundary, window) if t["side"] == "short"]
        # Gap-down subset: open < prev_low(=entry). Short at open, cover at close.
        rets: list[float] = []
        by_day: dict[str, list[float]] = defaultdict(list)
        for t in w:
            oc = open_close(con, t["symbol"], t["date"])
            if oc is None:
                continue
            o, c = oc
            if o < float(t["entry"]):  # confirmed gap-down through prev_low
                r = (o - c) / o        # short open->close
                rets.append(r)
                by_day[t["date"]].append(r)
        n = len(rets)
        mean = sum(rets) / n
        wins = sum(1 for x in rets if x > 0) / n
        # session-clustered bootstrap CI on the mean (resample trade dates)
        import random
        rng = random.Random(1234)
        days = list(by_day.values())
        boot = []
        for _ in range(5000):
            samp = [x for _ in days for x in rng.choice(days)]
            boot.append(sum(samp) / len(samp))
        boot.sort()
        lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]
        day_rets = [sum(v) / len(v) for v in by_day.values()]
        sharpe, mdd = sharpe_dd(day_rets)

        print(f"\n=== {window.upper()}  gap-down continuation (short open->close) ===")
        print(f"  n={n} gap-down trades over {len(by_day)} sessions")
        print(f"  mean = {mean*1e4:+.1f} bps   95% CI [{lo*1e4:+.1f}, {hi*1e4:+.1f}] bps"
              f"   win {wins*100:.0f}%")
        print(f"  Sharpe(ann) {sharpe:+.2f}   maxDD {mdd:.1f}%")
        for fb in FRICTION_BPS:
            net = mean * 1e4 - fb
            print(f"    net @ {fb}bps: {net:+.1f} bps  {'POSITIVE' if net > 0 else 'dead'}")

    print("\nRead: entry (market-on-open) and exit (market-on-close) are both honestly")
    print("fillable, so THIS is a tradeable test. If train mean's CI sits at/below")
    print("zero, the gap-continuation idea is dead in-sample and the stone is closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
