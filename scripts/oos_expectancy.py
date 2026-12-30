#!/usr/bin/env python3
"""Out-of-sample EXPECTANCY test for the base breakout rule (grade-agnostic).

The grade-rank question was answered (it does not rank). This asks the next,
separate question honestly: on the locked OOS test window, does a trade have a
positive NET expectancy at all -- and does it survive account friction?

Method:
* Same TIME split + power gate as oos_harness (reused).
* Mean NET return per trade with a deterministic bootstrap 95% CI.
* ``breakeven_bps`` = gross mean in bps = the round-trip underlying cost that
  zeroes the edge. Instrument is a debit spread, so true drag is worse.
* Verdict EDGE_POSITIVE only if the CI lower bound is > 0 at the applied cost.

Honesty breakdowns: results are reported overall AND per symbol AND per side,
because pooling a low-vol symbol (SPY) with a high-vol one (NVDA) lets the big
mover dominate the mean -- a per-symbol split exposes that instead of hiding it.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import (  # noqa: E402
    DEFAULT_MIN_TEST_N,
    LOCKED_BOUNDARY,
    drawer_hash,
    load_trades,
    net,
    split_by_date,
)

_BOOT_SEED = 2718
_BOOT_ITERS = 10000


def bootstrap_mean_ci(
    values: list[float], *, iters: int = _BOOT_ITERS, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, ci_low, ci_high) via deterministic percentile bootstrap."""
    n = len(values)
    mean = sum(values) / n
    rng = random.Random(_BOOT_SEED)
    means = []
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[int((1 - alpha / 2) * iters) - 1]
    return mean, lo, hi


def expectancy(trades: list[dict[str, Any]], cost_bps: float) -> dict[str, Any]:
    vals = [net(t, cost_bps) for t in trades]
    mean, lo, hi = bootstrap_mean_ci(vals)
    return {
        "n": len(vals),
        "mean_net_ret": mean,
        "ci_low": lo,
        "ci_high": hi,
        "breakeven_bps": (sum(t["ret"] for t in trades) / len(trades)) * 1e4,
        "positive": lo > 0,
    }


def _group(trades: list[dict[str, Any]], key: str) -> dict[str, list]:
    out: dict[str, list] = {}
    for t in trades:
        out.setdefault(str(t.get(key, "")), []).append(t)
    return out


def evaluate_expectancy(
    trades: list[dict[str, Any]],
    *,
    boundary: str = LOCKED_BOUNDARY,
    cost_bps: float = 0.0,
    min_test_n: int = DEFAULT_MIN_TEST_N,
) -> dict[str, Any]:
    _train, test = split_by_date(trades, boundary)
    result: dict[str, Any] = {
        "boundary": boundary,
        "cost_bps": cost_bps,
        "test_n": len(test),
        "test_hash": drawer_hash(test),
    }
    if len(test) < min_test_n:
        result["verdict"] = "INSUFFICIENT_DATA"
        result["needed_more_trades"] = min_test_n - len(test)
        return result

    result["overall"] = expectancy(test, cost_bps)
    result["by_symbol"] = {
        s: expectancy(g, cost_bps) for s, g in sorted(_group(test, "symbol").items())
    }
    result["by_side"] = {
        s: expectancy(g, cost_bps) for s, g in sorted(_group(test, "side").items())
    }
    result["verdict"] = (
        "EDGE_POSITIVE" if result["overall"]["positive"] else "NO_EDGE"
    )
    return result


def _fmt(label: str, s: dict[str, Any]) -> str:
    return (
        f"  {label:<10} n={s['n']:>4}  mean_net={s['mean_net_ret']:+.5f}  "
        f"95%CI=[{s['ci_low']:+.5f}, {s['ci_high']:+.5f}]  "
        f"breakeven={s['breakeven_bps']:+.1f}bps  "
        f"{'POS' if s['positive'] else '  .'}"
    )


def _print_report(r: dict[str, Any]) -> None:
    print(f"OOS boundary (locked): {r['boundary']}   test trades: {r['test_n']}")
    print(f"test drawer hash: {r['test_hash']}")
    print(f"cost applied: {r['cost_bps']:.1f} bps underlying round-trip\n")
    if r["verdict"] == "INSUFFICIENT_DATA":
        print("VERDICT: INSUFFICIENT_DATA "
              f"(need {r['needed_more_trades']} more test trades)")
        return
    print(_fmt("OVERALL", r["overall"]))
    print("\nby symbol:")
    for s, st in r["by_symbol"].items():
        print(_fmt(s or "(spy)", st))
    print("\nby side:")
    for s, st in r["by_side"].items():
        print(_fmt(s, st))
    print(f"\nVERDICT: {r['verdict']}  "
          "(EDGE_POSITIVE requires 95% CI lower bound > 0 at applied cost)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--min-test-n", type=int, default=DEFAULT_MIN_TEST_N)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    trades = load_trades(args.trades)
    result = evaluate_expectancy(
        trades,
        boundary=args.boundary,
        cost_bps=args.cost_bps,
        min_test_n=args.min_test_n,
    )
    _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
