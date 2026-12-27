"""QUANT FORGE III — preregistered discovery factory.

Protocol (frozen in PREREGISTRATION below BEFORE any data contact):

Discovery universe: WMT (genuinely unseen instrument — never touched
by QF-I/II; daily 2024-05-28→2026-09-17, 15m 2026-05-27→2026-09-18,
options 2026-05-27→2026-09-18). SPY frozen-dataset train/validation
splits remain legal for discovery (only the consumed HOLDOUT is
firewalled); SPY-unseen post-freeze data does not exist in the DB
(daily ends 2026-06-15 = freeze end), so replication uses WMT.

Families (each: statistic = one-tail z of per-session net pnl vs 0,
costs via quant_costs at lambda=0.1 primary; lambda grid {0,0.1,0.5}
as preregistered sensitivity; benchmarks: buy-and-hold passive +
2000-shuffle randomized null):
  F1 vwap_threshold (theta grid {2,5,10,20}bps, inner-fold selection)
  F2 opening_range (k=4 preregistered, no selection)
  F3 overnight_gap_fade (theta grid {20,50}bps, inner-fold selection)
  F4 gamma_positioning (WMT; coverage-gated; corr Fisher-z)

Claim rule: SUPPORTED requires BH-FDR(q=0.10) survival on the primary
(WMT) split AND directional replication on SPY train+validation
(legal splits) with the frozen parameters. Anything else is REJECTED
or UNTESTABLE, recorded permanently. Gross-positive is never alpha.

Distributed block-bootstrap (million-scale): per-session net series
from the winning/losing configs are resampled in blocks through the
QF scheduler (calibrated economics decide serial/mp/remote); the
bootstrap CI of the mean is the robustness statistic. The consumed
holdout is never resampled for discovery.

Research only. No broker. No orders. No profitability targets.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from .quant_governance import spec_hash

PREREGISTRATION = {
    "schema": 1,
    "preregistered_at": "2026-12-27",
    "mission": "QUANT FORGE III discovery (not confirmation)",
    "discovery_universe": {
        "primary": "WMT post-2026-05-27 eras (unseen instrument)",
        "replication": "SPY frozen train+validation splits (legal; holdout firewalled)",
        "firewalled": "dataset 52895372 holdout (consumed 2026-12-27)",
    },
    "statistic": "one-tail z of per-session net pnl (normal approx); F4: Fisher-z of GEX corr",
    "cost_model": {"basis_bps": 2.0, "spread": "mean(Corwin-Schultz, Roll) per session",
                   "impact_lambda_primary": 0.1, "lambda_sensitivity_grid": [0.0, 0.1, 0.5],
                   "notional_usd": 1_000_000},
    "families": {
        "F1_vwap_threshold": {"theta_bps_grid": [2.0, 5.0, 10.0, 20.0],
                              "selection": "inner purged folds (train pool only)"},
        "F2_opening_range": {"k_bars": 4, "selection": "none (preregistered)"},
        "F3_overnight_gap_fade": {"theta_bps_grid": [20.0, 50.0],
                                  "selection": "inner purged folds (train pool only)"},
        "F4_gamma_positioning": {"coverage_gate": "gamma sessions >= 30 and null_rate <= 0.5",
                                 "statistic": "Fisher z of corr(GEX proxy, next-session return)"},
    },
    "fdr": {"method": "Benjamini-Hochberg", "q": 0.10,
            "decision": "SUPPORTED iff BH-survives on primary AND replicates directionally on SPY legal splits with frozen params"},
    "benchmarks": ["buy-and-hold passive", "randomized-label permutation (2000, seed 20261227)"],
    "distributed_bootstrap": {"blocks": "session blocks, length 5", "resamples": 200000,
                             "executor": "quant_scheduler.choose() on measured economics"},
    "prohibited": ["tuning on consumed holdout", "synthetic options data",
                   "gross-as-alpha claims", "broker/order routing"],
}


def preregistration_hash() -> str:
    return spec_hash(PREREGISTRATION)


def write_preregistration(path: Path) -> dict:
    doc = {"spec": PREREGISTRATION, "spec_hash": preregistration_hash()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str))
    return doc


def z_of_mean(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    sd = statistics.stdev(xs)
    return statistics.fmean(xs) / (sd / math.sqrt(len(xs))) if sd > 0 else 0.0


def one_tail_p(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def block_bootstrap_mean_ci(series: list[float], *, n_resamples: int,
                            block_len: int = 5, seed: int = 20261227,
                            ci: float = 0.95) -> dict:
    """Circular block bootstrap of the mean (local reference impl;
    the million-scale distributed version lives in the driver via
    run_shard-compatible specs -- see quant_forge bench patterns)."""
    import random as _random
    n = len(series)
    if n < block_len:
        raise ValueError("series shorter than block length")
    rng = _random.Random(seed)
    means = []
    n_blocks = -(-n // block_len)
    for _ in range(n_resamples):
        total = 0.0
        for _b in range(n_blocks):
            start = rng.randrange(n)
            for j in range(block_len):
                total += series[(start + j) % n]
        means.append(total / (n_blocks * block_len))
    means.sort()
    lo_q = (1 - ci) / 2
    def _q(q):
        pos = q * (len(means) - 1)
        lo = int(math.floor(pos)); hi = min(lo + 1, len(means) - 1)
        return means[lo] * (1 - (pos - lo)) + means[hi] * (pos - lo)
    return {"n": n, "resamples": n_resamples, "block_len": block_len,
            "mean": statistics.fmean(series),
            "ci_lo": _q(lo_q), "ci_hi": _q(1 - lo_q),
            "frac_resamples_positive": sum(1 for m in means if m > 0) / len(means)}


def _boot_chunk(args):
    """One bootstrap chunk (top-level for ProcessPoolExecutor).
    Deterministic per-chunk seed; returns (count, positives, sum) so
    the merge is EXACT integer/float summation, never re-estimated."""
    import random as _random
    seed, count, block_len, series = args
    rng = _random.Random(seed)
    n = len(series)
    n_blocks = -(-n // block_len)
    pos = 0
    total = 0.0
    for _ in range(count):
        ssum = 0.0
        for _b in range(n_blocks):
            start = rng.randrange(n)
            for j in range(block_len):
                ssum += series[(start + j) % n]
        m = ssum / (n_blocks * block_len)
        if m > 0:
            pos += 1
        total += m
    return {"count": count, "positive": pos, "sum": total}


def distributed_block_bootstrap(series: list[float], *, total_resamples: int = 1_000_000,
                                block_len: int = 5, seed: int = 20261227,
                                workers: int = 4) -> dict:
    """Million-scale block bootstrap through the scheduler-chosen
    multiprocess executor (QF-III: committed, runnable producer for
    the receipt's 1M leg -- the QF-I draft's ad-hoc heredoc is gone).
    Chunks are seeded deterministically and merged exactly."""
    import multiprocessing as _mp
    from concurrent.futures import ProcessPoolExecutor
    n_chunks = workers
    per = total_resamples // n_chunks
    counts = [per] * n_chunks
    counts[-1] += total_resamples - per * n_chunks
    chunks = [(seed + i * 7919, c, block_len, list(series))
              for i, c in enumerate(counts)]
    ctx = _mp.get_context("fork") if "fork" in _mp.get_all_start_methods() else _mp.get_context()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        parts = list(ex.map(_boot_chunk, chunks))
    wall = time.perf_counter() - t0
    tot_n = sum(p["count"] for p in parts)
    tot_pos = sum(p["positive"] for p in parts)
    boot_mean = sum(p["sum"] for p in parts) / tot_n
    return {"resamples": tot_n, "wall_s": round(wall, 1),
            "frac_positive": tot_pos / tot_n, "boot_mean": boot_mean,
            "series_mean": statistics.fmean(series), "block_len": block_len,
            "workers": workers, "executor": f"multiprocess x{workers}",
            "chunks": parts,
            "producer": "cockpit.quant_factory.distributed_block_bootstrap"}
