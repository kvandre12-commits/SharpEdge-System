#!/usr/bin/env python3
"""Regime-matched unconditional baseline: signal, or just the 2026 tape?

A short-side edge can be real OR it can be an artifact of a regime that simply
favored shorts (short anything on a down-tape and you look smart). This isolates
the signal by comparing each signal trade to the UNCONDITIONAL return of the
same symbol, same direction, same holding period, in the same MARKET REGIME --
computed from NON-signal days only, so the signal never grades its own homework.

excess = signal_R - matched_unconditional_R. If the session-clustered CI on mean
excess clears zero, the signal adds information BEYOND the regime/tape. If not,
we were admiring the weather, not a skill.

Choices (stated, not hidden):
* Market regime = SPY ``vol_state`` (low/mid/high) by date, applied to every
  symbol. "Market regime" is market-wide; SPY is the market proxy and it is the
  only series covering NVDA's dates.
* Unconditional trade = enter at OPEN, exit at CLOSE, in pre-entry-ATR units.
  Same intraday holding as the signal; the entry-timing difference IS the signal.
* Longs and SPY are kept as controls. Measurement only; nothing tuned.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import LOCKED_BOUNDARY  # noqa: E402
from oos_vol_normalized import (  # noqa: E402
    attach_r_multiple,
    cluster_bootstrap_ci,
    compute_pre_entry_atr,
    load_trades_with_entry,
)

DEFAULT_ATR_WIN = 20


def select_window(
    trades: list[dict[str, Any]], boundary: str, window: str
) -> list[dict[str, Any]]:
    """Slice trades by window: 'oos' (>=boundary), 'train' (<boundary), 'all'."""
    if window == "all":
        return list(trades)
    if window == "train":
        return [t for t in trades if t["date"] < boundary]
    return [t for t in trades if t["date"] >= boundary]


def load_market_regime(
    db_path: str, regime_symbol: str = "SPY", col: str = "vol_state"
) -> dict[str, str]:
    con = sqlite3.connect(db_path)
    try:
        return {
            d: lab
            for d, lab in con.execute(
                f"SELECT date, {col} FROM regime_daily WHERE symbol = ?",
                (regime_symbol,),
            )
            if lab not in (None, "", "unknown")
        }
    finally:
        con.close()


def load_daily_ohlc(db_path: str, symbols: list[str]) -> dict[str, list[dict]]:
    con = sqlite3.connect(db_path)
    try:
        out: dict[str, list[dict]] = {}
        for sym in symbols:
            out[sym] = [
                {"date": d, "open": o, "high": h, "low": lo, "close": c}
                for d, o, h, lo, c in con.execute(
                    "SELECT date, open, high, low, close FROM bars_daily "
                    "WHERE symbol = ? ORDER BY date ASC",
                    (sym,),
                )
            ]
        return out
    finally:
        con.close()


def build_unconditional(
    bars_by_symbol: dict[str, list[dict]],
    atr_maps: dict[str, dict[str, float]],
    regime_by_date: dict[str, str],
    signal_days: set[tuple[str, str, str]],
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Mean unconditional R per (symbol, side, regime) from NON-signal days."""
    acc: dict[tuple[str, str, str], list[float]] = {}
    for sym, bars in bars_by_symbol.items():
        atr = atr_maps.get(sym, {})
        for b in bars:
            date = b["date"]
            a = atr.get(date)
            regime = regime_by_date.get(date)
            if a is None or not a or regime is None or b["open"] in (None, 0):
                continue
            move = float(b["close"]) - float(b["open"])  # long $ move
            for side, r in (("long", move / a), ("short", -move / a)):
                if (sym, date, side) in signal_days:
                    continue  # exclude signal days from their own baseline
                acc.setdefault((sym, side, regime), []).append(r)
    return {
        k: {"mean_R": sum(v) / len(v), "n": len(v)} for k, v in acc.items()
    }


def attach_excess(
    signal_trades: list[dict[str, Any]],
    baseline: dict[tuple[str, str, str], dict[str, float]],
    regime_by_date: dict[str, str],
) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    skipped = 0
    for t in signal_trades:
        regime = regime_by_date.get(t["date"])
        base = baseline.get((t.get("symbol", ""), t["side"], regime)) if regime else None
        if base is None:
            skipped += 1
            continue
        kept.append(
            {
                **t,
                "regime": regime,
                "baseline_R": base["mean_R"],
                "excess": t["r_multiple"] - base["mean_R"],
            }
        )
    return kept, skipped


def _stat(trades: list[dict[str, Any]]) -> dict[str, Any]:
    mean, lo, hi, nclus = cluster_bootstrap_ci(trades, value="excess")
    sig_mean = sum(t["r_multiple"] for t in trades) / len(trades)
    base_mean = sum(t["baseline_R"] for t in trades) / len(trades)
    return {
        "n": len(trades), "sessions": nclus,
        "signal_R": sig_mean, "baseline_R": base_mean,
        "excess": mean, "ci_low": lo, "ci_high": hi, "positive": lo > 0,
    }


def breakdown(trades: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list] = {"OVERALL": trades}
    for t in trades:
        groups.setdefault(f"{t.get('symbol','?')} x {t['side']}", []).append(t)
        groups.setdefault(f"side={t['side']}", []).append(t)
        groups.setdefault(f"symbol={t.get('symbol','?')}", []).append(t)
    return {k: _stat(v) for k, v in groups.items() if len(v) >= 2}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--db", default="data/spy_truth.db")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--win", type=int, default=DEFAULT_ATR_WIN)
    ap.add_argument("--regime-col", default="vol_state")
    ap.add_argument(
        "--window", default="oos", choices=["oos", "train", "all"],
        help="oos=>=boundary (discovery), train=<boundary (independent holdout)",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    trades = load_trades_with_entry(args.trades)
    trades = select_window(trades, args.boundary, args.window)
    symbols = sorted({t.get("symbol", "") for t in trades if t.get("symbol")})

    atr_maps = {
        s: compute_pre_entry_atr(b, args.win)
        for s, b in load_daily_ohlc(args.db, symbols).items()
    }
    sig, dropped = attach_r_multiple(trades, atr_maps)
    regime_by_date = load_market_regime(args.db, col=args.regime_col)
    signal_days = {(t["symbol"], t["date"], t["side"]) for t in sig}
    baseline = build_unconditional(
        load_daily_ohlc(args.db, symbols), atr_maps, regime_by_date, signal_days
    )
    rows, skipped = attach_excess(sig, baseline, regime_by_date)

    wlabel = {"oos": f">= {args.boundary} (OOS/discovery)",
              "train": f"< {args.boundary} (TRAIN/independent holdout)",
              "all": "ALL"}[args.window]
    print(f"window: {wlabel}   "
          f"market regime: SPY {args.regime_col}   symbols: {', '.join(symbols)}")
    print(f"signal trades: {len(sig)} (dropped no-ATR {dropped})   "
          f"matched: {len(rows)} (skipped no-regime/baseline {skipped})\n")
    bd = breakdown(rows)
    order = (["OVERALL"]
             + sorted(k for k in bd if " x " in k)
             + sorted(k for k in bd if k.startswith("side="))
             + sorted(k for k in bd if k.startswith("symbol=")))
    for k in order:
        s = bd[k]
        flag = "ADDS INFO" if s["positive"] else "    ."
        print(f"  {k:<16} n={s['n']:>4} sess={s['sessions']:>3} "
              f"sig={s['signal_R']:+.3f}R base={s['baseline_R']:+.3f}R "
              f"excess={s['excess']:+.3f}R CI=[{s['ci_low']:+.3f},"
              f"{s['ci_high']:+.3f}] {flag}")
    print("\n(excess = signal_R - regime-matched unconditional_R, non-signal days. "
          "CI = session-clustered. ADDS INFO = CI low > 0. Measurement only.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
