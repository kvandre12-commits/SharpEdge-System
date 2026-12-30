#!/usr/bin/env python3
"""Pool the same-day breakout backtest across symbols to grow the OOS drawer.

Why: the grade-ranking question needs a few hundred OOS (>= boundary) trades.
A single symbol accumulates them only as fast as calendar time. Running the
IDENTICAL rule across several liquid symbols adds independent trades INSIDE the
same locked test window -- a cross-sectional sample, not boundary-fishing.

It treats ``backtest_same_day_breakouts.py`` as a black box driven by its
existing ``SYMBOL`` env knob, tags each symbol's trades, pools them, restores
the canonical SPY artifacts, and (optionally) runs the OOS harness on the pool.

Honesty constraint: a symbol only contributes if it has BOTH daily bars and a
``features_daily`` grade. No grade, no trade -- we never fabricate a strength.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import oos_harness  # noqa: E402

DB_PATH = os.getenv("SPY_DB_PATH", "data/spy_truth.db")
TRADES_CSV = "outputs/breakout_backtest_trades.csv"
POOLED_CSV = "outputs/breakout_backtest_trades_pooled.csv"
BACKTEST = str(ROOT / "scripts" / "backtest_same_day_breakouts.py")


def symbols_with_grades(db_path: str) -> list[str]:
    """Symbols that have BOTH daily bars and a features_daily grade."""
    con = sqlite3.connect(db_path)
    try:
        bars = {r[0] for r in con.execute("SELECT DISTINCT symbol FROM bars_daily")}
        try:
            feats = {
                r[0] for r in con.execute("SELECT DISTINCT symbol FROM features_daily")
            }
        except sqlite3.OperationalError:
            feats = set()
    finally:
        con.close()
    return sorted(bars & feats)


def _run_backtest_for(symbol: str) -> list[dict[str, Any]]:
    env = dict(os.environ, SYMBOL=symbol)
    subprocess.run(
        [sys.executable, BACKTEST, "--cost-bps", "0"],
        env=env,
        check=True,
        capture_output=True,
    )
    with open(TRADES_CSV, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["symbol"] = symbol
    return rows


def rows_in_test_window(rows: list[dict[str, Any]], boundary: str) -> int:
    return sum(1 for r in rows if r.get("date", "") >= boundary)


def pool_symbols(
    symbols: list[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run each symbol, return (pooled_rows, per_symbol_count). SPY last."""
    ordered = [s for s in symbols if s != "SPY"] + (["SPY"] if "SPY" in symbols else [])
    pooled: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for sym in ordered:
        rows = _run_backtest_for(sym)
        counts[sym] = len(rows)
        pooled.extend(rows)
    return pooled, counts


def write_pooled(rows: list[dict[str, Any]], path: str) -> None:
    if not rows:
        Path(path).write_text("")
        return
    fields = list(rows[0].keys())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--symbols",
        default="",
        help="comma list; default = all symbols with bars+grades",
    )
    ap.add_argument("--boundary", default=oos_harness.LOCKED_BOUNDARY)
    ap.add_argument("--min-test-n", type=int, default=oos_harness.DEFAULT_MIN_TEST_N)
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--run-oos", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else symbols_with_grades(DB_PATH)
    )
    if not symbols:
        print("No symbols with both daily bars and features_daily grades.")
        return 1

    print(f"Pooling symbols: {', '.join(symbols)}")
    pooled, counts = pool_symbols(symbols)
    write_pooled(pooled, POOLED_CSV)

    test_n = rows_in_test_window(pooled, args.boundary)
    print("\nper-symbol trades:")
    for sym, n in counts.items():
        print(f"  {sym}: {n}")
    print(f"\npooled trades: {len(pooled)}  (wrote {POOLED_CSV})")
    print(
        f"OOS test-window (>= {args.boundary}): {test_n} / {args.min_test_n} target"
    )
    if test_n < args.min_test_n:
        print(f"  {args.min_test_n - test_n} more OOS trades needed.")

    if args.run_oos:
        trades = oos_harness.load_trades(POOLED_CSV)
        result = oos_harness.evaluate(
            trades,
            boundary=args.boundary,
            cost_bps=args.cost_bps,
            min_test_n=args.min_test_n,
        )
        print("\n--- OOS harness on pooled trades ---")
        oos_harness._print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
