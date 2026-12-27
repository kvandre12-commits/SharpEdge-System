"""QF-II scheduler: economics, crossover algebra, partition invariance.

Run: python3 -m pytest tests/test_quant_scheduler.py -q
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.quant_forge import build_plan, run_plan_local, run_plan_serial  # noqa: E402
from cockpit.quant_kernels import canonical_sha256, run_shard  # noqa: E402
from cockpit.quant_scheduler import (  # noqa: E402
    EconParams, calibrate_dispatch_overhead, choose, crossover_mp_remote,
    knuth_stream_check, predict_multiprocess, predict_remote, predict_serial,
    remote_ups_from_shards, shard_seed_independence,
)

MC = {"S0": 100.0, "r": 0.03, "sigma": 0.20, "T": 1.0, "steps": 32,
      "hist_edges": [50, 75, 90, 100, 110, 125, 150, 200]}


def econ(**kw):
    base = dict(ups_serial=100_000.0, mp_efficiency={2: 0.85, 4: 0.7},
                mp_spawn_overhead_s=0.5, ups_remote_assumed=300_000.0,
                dispatch_overhead_s=30.0, local_workers=2, remote_slots=4)
    base.update(kw)
    return EconParams(**base)


def test_predictions_monotone_and_sane():
    e = econ()
    assert predict_serial(100_000, e) == pytest.approx(1.0)
    # at 100k with 0.5s spawn vs 1.0s serial, mp genuinely LOSES (1.09 > 1.0):
    # the spawn overhead is not repaid below the crossover (~121k units).
    assert predict_multiprocess(100_000, e) > predict_serial(100_000, e)
    assert predict_multiprocess(1_000_000, e) < predict_serial(1_000_000, e)
    # remote at 1M: aggregate rate wins but 30s dispatch not yet repaid
    assert predict_remote(1_000_000, e) > predict_multiprocess(1_000_000, e)
    assert predict_remote(50_000_000, e) < predict_multiprocess(50_000_000, e)
    # spawn overhead dominates tiny jobs in mp prediction
    assert predict_multiprocess(100, e) > predict_serial(100, e)


def test_crossover_algebra():
    e = econ()
    cx = e.mp_efficiency  # noqa (touch)
    from cockpit.quant_scheduler import crossover_serial_mp
    c = crossover_serial_mp(e)
    # at crossover, serial and mp predictions are equal (within fp noise)
    assert predict_serial(int(c), e) == pytest.approx(
        predict_multiprocess(int(c), e), rel=0.01)
    # remote crossover: remote aggregate rate better -> finite
    c2 = crossover_mp_remote(e)
    assert math.isfinite(c2) and c2 > 0
    assert predict_remote(int(c2), e) == pytest.approx(
        predict_multiprocess(int(c2), e), rel=0.02)
    # remote effectively dead (ups=1/slot): crossover is still finite
    # mathematically (the local slots inside the remote strategy add
    # aggregate rate) but astronomically large; with ZERO dispatch
    # advantage the slope test returns inf only when the remote
    # aggregate rate cannot beat mp (negative dispatch, absurd) --
    # the honest assertion is the magnitude, not infinity.
    e_bad = econ(ups_remote_assumed=1.0, dispatch_overhead_s=30.0)
    assert crossover_mp_remote(e_bad) > 10_000_000


def test_choose_strategy_bands():
    e = econ()
    # tiny: serial (allow_remote False to isolate local band logic)
    d = choose(1_000, e, allow_remote=False)
    assert d.strategy == "serial"
    # mid: multiprocess
    d = choose(200_000, e, allow_remote=False)
    assert d.strategy == "multiprocess"
    # huge with remote economics: remote (fabric present in this repo now;
    # falls back gracefully if gh missing -- then mp must win instead)
    d = choose(50_000_000, e, allow_remote=True)
    assert d.strategy in ("remote", "multiprocess")
    if d.strategy == "remote":
        assert 50_000_000 > d.crossover_mp_remote_units


def test_choose_remote_refused_without_economics():
    e = econ(dispatch_overhead_s=0.0, ups_remote_assumed=0.0)
    d = choose(50_000_000, e, allow_remote=True)
    assert d.strategy != "remote"
    assert "excluded" in d.reason
    with pytest.raises(RuntimeError):
        choose(1000, e, force="remote")


def test_calibration_helpers():
    assert calibrate_dispatch_overhead([28.0, 30.0, 31.0, 90.0]) == pytest.approx(30.5)
    assert calibrate_dispatch_overhead([]) == 0.0
    shards = [{"units": 1000, "compute_seconds": 0.5},
              {"units": 3000, "compute_seconds": 1.5}]
    assert remote_ups_from_shards(shards) == pytest.approx(2000.0)
    assert remote_ups_from_shards([]) == 0.0


def test_partition_invariance_all_strategies():
    # QF-II item 7, characterized honestly per kernel:
    # - walk_forward: EXACT partition invariance (per-window streams are
    #   global-index seeded; shard concat == whole, pinned by QF-I's
    #   test_walk_forward_shards_cover_disjoint_windows).
    # - stream kernels (MC/VWAP/stress/bootstrap): each shard seeds its
    #   OWN PCG64 stream, so concatenation CANNOT equal the whole-run
    #   stream bit-for-bit. The governing property is STATISTICAL
    #   invariance: merged moments agree within sampling error, and
    #   re-partitioning (2 vs 4 shards) agrees within sampling error.
    #   Demanding bit-equality here would be a false claim; we pin the
    #   true property instead.
    import math as _m
    total = 20_000
    whole = run_shard(build_plan("monte_carlo", total, MC, 1)[0])
    agg = {}
    for nshards in (2, 4):
        specs = build_plan("monte_carlo", total, MC, nshards)
        shards = run_plan_local(specs, 2)
        ssum = sum(s["result"]["sum"] for s in shards)
        scount = sum(s["result"]["count"] for s in shards)
        hist = [sum(c) for c in zip(*[s["result"]["hist_counts"] for s in shards])]
        assert scount == total
        # finite hist edges [50,200] exclude a few tails (QF-I lesson);
        # in-bounds must be <= total and within 0.5% of it for these params
        assert 0.995 * total <= sum(hist) <= total
        agg[nshards] = ssum
        # within 4-sigma of the whole-run mean (both are valid MC estimates
        # of the same quantity; SE of the difference ~ sqrt(2)*sigma/sqrt(N))
        mean_w = whole["result"]["sum"] / total
        std_w = _m.sqrt(max(whole["result"]["sumsq"] / total - mean_w ** 2, 0.0))
        se_diff = std_w * _m.sqrt(2.0 / total)
        assert abs(ssum / total - mean_w) < 4 * se_diff
    # 2-shard and 4-shard merges agree within the same sampling envelope
    mean2 = agg[2] / total
    assert abs(agg[4] / total - mean2) < 4 * se_diff


def test_stream_independence_empirical():
    # QF-II item 7: distinct shard streams must be statistically
    # independent (no seed aliasing / overlap). Check: correlation of
    # per-shard MC sums across many seeds is ~0, and shard seeds differ.
    rep = shard_seed_independence("monte_carlo", MC, n_shards=16,
                                  units_per_shard=2_000)
    assert rep["all_seeds_distinct"] is True
    assert abs(rep["mean_pairwise_correlation"]) < 0.35  # n=16 pairs: |r|<0.35 ~ null
    # streams are not identical: sums differ across shards
    assert rep["distinct_sums"] == rep["n_shards"]
    # knuth-style uniformity of the seed derivation itself
    k = knuth_stream_check()
    assert k["distinct"] == k["n"]
    assert 0.35 < k["mean_unit"] < 0.65
