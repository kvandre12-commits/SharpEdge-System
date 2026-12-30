#!/usr/bin/env python3
"""Volatility-normalized OOS expectancy: is it signal, or just NVDA being jumpy?

Pooling raw % returns lets a high-vol symbol dominate the mean. This expresses
every trade as an R-multiple (price move / pre-entry ATR), so a 1-ATR move in
SPY and a 1-ATR move in NVDA count the same. If the short-side edge survives
this, it is information; if it evaporates, it was volatility.

Discipline baked in (per the agreed spec):
* ATR uses TRUE RANGES THROUGH THE PRIOR CLOSE ONLY -- never the entry day's own
  range (that would be lookahead for an intraday breakout entry).
* Full symbol x direction breakdown. Longs and SPY are KEPT as comparison
  groups, never dropped for being insignificant.
* Session-CLUSTERED bootstrap CIs: trades in the same session are dependent, so
  we resample sessions (dates), not individual trades.
* Measurement only. No thresholds tuned, no permissions touched. The short-side
  concentration is treated as an exploratory hypothesis, reported not acted on.
"""

from __future__ import annotations

import argparse
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import LOCKED_BOUNDARY  # noqa: E402

_CLUSTER_SEED = 31337
_CLUSTER_ITERS = 10000
DEFAULT_ATR_WIN = 20


def compute_pre_entry_atr(
    bars: list[dict[str, Any]], win: int = DEFAULT_ATR_WIN
) -> dict[str, float]:
    """date -> ATR using true ranges STRICTLY BEFORE that date (no lookahead).

    ``bars`` are one symbol's daily rows sorted ascending with high/low/close.
    """
    bars = sorted(bars, key=lambda b: b["date"])
    tr: list[float] = []  # tr[i] aligns to bars[i]; tr[0] undefined -> None
    trs: list[float | None] = [None]
    for i in range(1, len(bars)):
        prev_close = float(bars[i - 1]["close"])
        hi = float(bars[i]["high"])
        lo = float(bars[i]["low"])
        trs.append(max(hi - lo, abs(hi - prev_close), abs(lo - prev_close)))

    min_periods = max(5, win // 2)
    out: dict[str, float] = {}
    for i in range(len(bars)):
        # Strictly-prior window: true ranges for days < i.
        window = [t for t in trs[max(1, i - win):i] if t is not None]
        if len(window) >= min_periods:
            out[bars[i]["date"]] = sum(window) / len(window)
    return out


def load_atr_maps(
    db_path: str, symbols: list[str], win: int
) -> dict[str, dict[str, float]]:
    con = sqlite3.connect(db_path)
    try:
        maps: dict[str, dict[str, float]] = {}
        for sym in symbols:
            rows = [
                {"date": d, "high": h, "low": lo, "close": c}
                for d, h, lo, c in con.execute(
                    "SELECT date, high, low, close FROM bars_daily "
                    "WHERE symbol = ? ORDER BY date ASC",
                    (sym,),
                )
            ]
            maps[sym] = compute_pre_entry_atr(rows, win)
        return maps
    finally:
        con.close()


def attach_r_multiple(
    trades: list[dict[str, Any]], atr_maps: dict[str, dict[str, float]]
) -> tuple[list[dict[str, Any]], int]:
    """Add 'r_multiple' = signed price move / pre-entry ATR. Returns (kept, dropped)."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    for t in trades:
        atr = atr_maps.get(t.get("symbol", ""), {}).get(t["date"])
        entry = t.get("entry")
        if atr is None or not atr or entry in (None, "", 0):
            dropped += 1
            continue
        # ret already encodes side sign; ret*entry = signed $ move (profit).
        price_move = t["ret"] * float(entry)
        kept.append({**t, "atr_at_entry": atr, "r_multiple": price_move / atr})
    return kept, dropped


def cluster_bootstrap_ci(
    trades: list[dict[str, Any]],
    *,
    value: str = "r_multiple",
    cluster: str = "date",
    iters: int = _CLUSTER_ITERS,
    alpha: float = 0.05,
) -> tuple[float, float, float, int]:
    """(mean, ci_low, ci_high, n_clusters) resampling whole sessions."""
    vals = [t[value] for t in trades]
    mean = sum(vals) / len(vals)
    clusters: dict[str, list[float]] = {}
    for t in trades:
        clusters.setdefault(str(t[cluster]), []).append(t[value])
    keys = list(clusters.keys())
    rng = random.Random(_CLUSTER_SEED)
    means = []
    for _ in range(iters):
        pool: list[float] = []
        for _ in range(len(keys)):
            pool.extend(clusters[keys[rng.randrange(len(keys))]])
        means.append(sum(pool) / len(pool))
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[int((1 - alpha / 2) * iters) - 1]
    return mean, lo, hi, len(keys)


def _stat(trades: list[dict[str, Any]]) -> dict[str, Any]:
    mean, lo, hi, nclus = cluster_bootstrap_ci(trades)
    return {
        "n": len(trades),
        "sessions": nclus,
        "mean_R": mean,
        "ci_low": lo,
        "ci_high": hi,
        "positive": lo > 0,
    }


def breakdown(trades: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list] = {"OVERALL": trades}
    for t in trades:
        groups.setdefault(f"{t.get('symbol','?')} x {t['side']}", []).append(t)
        groups.setdefault(f"side={t['side']}", []).append(t)
        groups.setdefault(f"symbol={t.get('symbol','?')}", []).append(t)
    return {k: _stat(v) for k, v in groups.items() if len(v) >= 2}


def load_trades_with_entry(path: str) -> list[dict[str, Any]]:
    """Load pooled trades carrying the fields vol-normalization needs."""
    import csv

    out: list[dict[str, Any]] = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if not r.get("date") or r.get("ret") in (None, ""):
                continue
            entry = r.get("entry")
            out.append(
                {
                    "date": r["date"],
                    "side": r.get("side", ""),
                    "symbol": r.get("symbol", ""),
                    "ret": float(r["ret"]),
                    "entry": float(entry) if entry not in (None, "") else None,
                }
            )
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--db", default="data/spy_truth.db")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--win", type=int, default=DEFAULT_ATR_WIN)
    ap.add_argument("--all", action="store_true", help="use all trades, not just OOS")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    trades = load_trades_with_entry(args.trades)
    if not args.all:
        trades = [t for t in trades if t["date"] >= args.boundary]
    symbols = sorted({t.get("symbol", "") for t in trades if t.get("symbol")})
    atr_maps = load_atr_maps(args.db, symbols, args.win)
    norm, dropped = attach_r_multiple(trades, atr_maps)

    print(f"window: {'ALL' if args.all else '>= ' + args.boundary}   "
          f"ATR win: {args.win}   symbols: {', '.join(symbols)}")
    print(f"trades normalized: {len(norm)}   dropped (no pre-entry ATR): {dropped}\n")
    rows = breakdown(norm)
    order = (["OVERALL"]
             + sorted(k for k in rows if " x " in k)
             + sorted(k for k in rows if k.startswith("side="))
             + sorted(k for k in rows if k.startswith("symbol=")))
    for k in order:
        s = rows[k]
        flag = "POS" if s["positive"] else "  ."
        print(f"  {k:<16} n={s['n']:>4} sess={s['sessions']:>3} "
              f"mean={s['mean_R']:+.3f}R  95%CI=[{s['ci_low']:+.3f}, "
              f"{s['ci_high']:+.3f}]R  {flag}")
    print("\n(R = price move / pre-entry ATR; CI = session-clustered bootstrap. "
          "Longs & SPY kept as controls. Measurement only.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
