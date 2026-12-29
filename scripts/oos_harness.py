#!/usr/bin/env python3
"""Out-of-sample judgment harness for the strength-grade edge claim.

Discipline this encodes (not decoration -- the whole point):

* TIME split, never random. Train = sessions before a LOCKED boundary date,
  Test = sessions on/after it. Random shuffling leaks the future into the past.
* The boundary is a committed constant. You tune on TRAIN. You read TEST once.
* POWER GATE FIRST. If the test drawer is too small to answer the question, the
  verdict is ``INSUFFICIENT_DATA`` -- an edge claim is simply not permitted. A
  harness that can't say "not enough data yet" is overfitting with ceremony.
* First question, and only this one: *does the strength grade rank returns at
  all?* Measured by Spearman rank correlation (grade vs NET per-trade return)
  on the test set, with a deterministic permutation p-value.
* Tamper-evidence: a hash of the exact test rows is printed, and every test
  evaluation is appended to outputs/oos_judgments.jsonl with a timestamp, so
  re-opening the drawer leaves a trail.

This file makes NO edge claim by itself. It reports what the numbers permit.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
from typing import Any

# --- LOCKED TEST DRAWER -------------------------------------------------------
# Change this only with eyes open; it is the line between tuning and judgment.
LOCKED_BOUNDARY = "2026-01-01"
# Minimum test-set trades before ANY ranking verdict is allowed. A few hundred
# is the honest floor for a rank question across 3-4 grade buckets.
DEFAULT_MIN_TEST_N = 200
_PERM_SEED = 1729
_PERM_ITERS = 10000

Trade = dict[str, Any]


def load_trades(path: str) -> list[Trade]:
    rows: list[Trade] = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if not r.get("date") or r.get("ret") in (None, ""):
                continue
            rows.append(
                {
                    "date": r["date"],
                    "side": r.get("side", ""),
                    "symbol": r.get("symbol", ""),
                    "ret": float(r["ret"]),
                    "grade": int(float(r["permission_strength_live"])),
                }
            )
    return rows


def net(trade: Trade, cost_bps: float) -> float:
    return trade["ret"] - cost_bps / 1e4


def split_by_date(
    trades: list[Trade], boundary: str
) -> tuple[list[Trade], list[Trade]]:
    """(train, test) where train = date < boundary, test = date >= boundary."""
    train = [t for t in trades if t["date"] < boundary]
    test = [t for t in trades if t["date"] >= boundary]
    return train, test


def _rank(values: list[float]) -> list[float]:
    """Average-rank the values (ties share the mean of their rank span)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / (vx**0.5 * vy**0.5)


def spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_rank(xs), _rank(ys))


def grade_rank_test(
    trades: list[Trade], cost_bps: float
) -> dict[str, Any]:
    """Spearman(grade, net_return) with a deterministic permutation p-value."""
    grades = [float(t["grade"]) for t in trades]
    rets = [net(t, cost_bps) for t in trades]
    if len(set(grades)) < 2 or len(trades) < 3:
        return {"rho": None, "p_value": None, "n": len(trades)}
    rho = spearman(grades, rets)
    rng = random.Random(_PERM_SEED)
    shuffled = list(rets)
    hits = 0
    for _ in range(_PERM_ITERS):
        rng.shuffle(shuffled)
        if abs(spearman(grades, shuffled)) >= abs(rho) - 1e-12:
            hits += 1
    return {"rho": rho, "p_value": (hits + 1) / (_PERM_ITERS + 1), "n": len(trades)}


def per_grade_expectancy(trades: list[Trade], cost_bps: float) -> dict[int, dict]:
    out: dict[int, dict] = {}
    by_grade: dict[int, list[float]] = {}
    for t in trades:
        by_grade.setdefault(t["grade"], []).append(net(t, cost_bps))
    for g, vals in sorted(by_grade.items()):
        mean = sum(vals) / len(vals)
        out[g] = {"n": len(vals), "mean_net_ret": mean}
    return out


def drawer_hash(test: list[Trade]) -> str:
    payload = sorted((t["date"], t["side"], f"{t['ret']:.8f}") for t in test)
    blob = json.dumps(payload, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def evaluate(
    trades: list[Trade],
    *,
    boundary: str = LOCKED_BOUNDARY,
    cost_bps: float = 0.0,
    min_test_n: int = DEFAULT_MIN_TEST_N,
    alpha: float = 0.05,
) -> dict[str, Any]:
    train, test = split_by_date(trades, boundary)
    result: dict[str, Any] = {
        "boundary": boundary,
        "cost_bps": cost_bps,
        "min_test_n": min_test_n,
        "train_n": len(train),
        "test_n": len(test),
        "test_hash": drawer_hash(test),
        "train_per_grade": per_grade_expectancy(train, cost_bps),
    }
    if len(test) < min_test_n:
        result["verdict"] = "INSUFFICIENT_DATA"
        result["needed_more_trades"] = min_test_n - len(test)
        return result

    rank = grade_rank_test(test, cost_bps)
    result["test_per_grade"] = per_grade_expectancy(test, cost_bps)
    result["spearman_rho"] = rank["rho"]
    result["p_value"] = rank["p_value"]
    if rank["rho"] is None or rank["p_value"] is None:
        result["verdict"] = "INSUFFICIENT_DATA"
    elif rank["rho"] > 0 and rank["p_value"] < alpha:
        result["verdict"] = "GRADE_RANKS_RETURNS"
    else:
        result["verdict"] = "NO_VALIDATED_RANK"
    return result


def _log_judgment(result: dict[str, Any], log_path: str) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    entry = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), **result}
    with open(log_path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _print_report(result: dict[str, Any]) -> None:
    print(f"OOS boundary (locked): {result['boundary']}")
    print(f"train trades: {result['train_n']}   test trades: {result['test_n']}")
    print(f"test drawer hash: {result['test_hash']}")
    print(f"cost applied: {result['cost_bps']:.1f} bps underlying round-trip\n")
    if result["verdict"] == "INSUFFICIENT_DATA":
        need = result.get("needed_more_trades")
        print("VERDICT: INSUFFICIENT_DATA")
        if need is not None:
            print(
                f"  test set has {result['test_n']} trades; "
                f"need >= {result['min_test_n']} ({need} more) before any "
                "ranking claim is permitted."
            )
        return
    print("per-grade NET expectancy (TEST):")
    for g, s in result["test_per_grade"].items():
        print(f"  grade {g}: n={s['n']:>4}  mean_net_ret={s['mean_net_ret']:+.5f}")
    print(f"\nSpearman(grade, net_ret) = {result['spearman_rho']:+.4f}")
    print(f"permutation p-value      = {result['p_value']:.4f}")
    print(f"\nVERDICT: {result['verdict']}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades.csv")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--min-test-n", type=int, default=DEFAULT_MIN_TEST_N)
    ap.add_argument("--log", default="outputs/oos_judgments.jsonl")
    ap.add_argument(
        "--no-log", action="store_true", help="do not append to the judgment log"
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    trades = load_trades(args.trades)
    result = evaluate(
        trades,
        boundary=args.boundary,
        cost_bps=args.cost_bps,
        min_test_n=args.min_test_n,
    )
    _print_report(result)
    if not args.no_log:
        _log_judgment(result, args.log)
        print(f"\n(judgment appended to {args.log})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
