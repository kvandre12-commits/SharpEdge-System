"""QUANT FORGE governance + determinism tests (engine-level).

Run: python3 -m pytest tests/test_quant_forge.py -q
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.quant_kernels import canonical_sha256, kernel_sha256, run_shard  # noqa: E402
from cockpit.quant_forge import (  # noqa: E402
    adaptive_partition, aggregate, build_plan, multiple_testing,
    run_plan_local, verify_shards,
)

SEED = 20261227
MC = {"S0": 100.0, "r": 0.03, "sigma": 0.20, "T": 1.0, "steps": 32,
      "hist_edges": [50, 75, 90, 100, 110, 125, 150, 200]}


def spec(wl, units, params, idx=0, count=1, seed=SEED):
    return {"workload": wl, "shard_index": idx, "shard_count": count,
            "units": units, "master_seed": seed, "params": params}


def test_partition_exact_and_deterministic():
    assert adaptive_partition(10, [1, 1, 1]) == [4, 3, 3]
    assert sum(adaptive_partition(999983, [4, 4, 6, 6])) == 999983
    with pytest.raises(ValueError):
        adaptive_partition(10, [1, 0])


def test_mc_shard_reproducible_and_unbiased():
    s = spec("monte_carlo", 40000, MC)
    a, b = run_shard(s), run_shard(s)
    assert canonical_sha256(a) == canonical_sha256(b)
    mean = a["result"]["sum"] / 40000
    fwd = 100.0 * math.exp(0.03)
    assert abs(mean - fwd) / fwd < 0.01  # ~5 sigma of MC error at n=40k


def test_mc_shards_distinct_streams():
    a = run_shard(spec("monte_carlo", 1000, MC, idx=0, count=2))
    b = run_shard(spec("monte_carlo", 1000, MC, idx=1, count=2))
    assert a["shard_seed"] != b["shard_seed"]
    assert canonical_sha256(a) != canonical_sha256(b)


def test_parallel_equals_serial():
    specs = build_plan("monte_carlo", 40000, MC, 4)
    par = run_plan_local(specs, 2)
    ser = [run_shard(s) for s in specs]
    assert [canonical_sha256(x) for x in par] == [canonical_sha256(x) for x in ser]


def test_verify_catches_tamper_and_dup():
    specs = build_plan("monte_carlo", 4000, MC, 2)
    shards = [run_shard(s) for s in specs]
    import json as _j
    bad = [_j.loads(_j.dumps(shards[0]))]
    bad[0]["result"]["sum"] += 1.0
    with pytest.raises(ValueError):
        verify_shards("monte_carlo", bad + shards[1:], specs)
    with pytest.raises(ValueError):
        verify_shards("monte_carlo", shards + [shards[0]], specs)


def test_vwap_costs_reduce_pnl():
    params = {"days": 10, "bars_per_day": 39, "vol_bps": 8.0, "S0": 100.0,
              "cost_bps": 2.0, "slippage_bps": 1.0}
    r = run_shard(spec("vwap_backtest", 2000, params))["result"]
    assert r["fees_sum"] > 0
    assert abs(sum(r["pnl_net"]) - (r["pnl_gross_sum"] - r["fees_sum"])) < 1e-6 * max(1, abs(r["pnl_gross_sum"]))


def test_options_known_value_and_parity():
    s = spec("options", 1, {"S": 100.0, "r": 0.05,
                            "rows": [{"K": 100, "T": 1.0, "sigma": 0.2}]})
    row = run_shard(s)["result"]["rows"][0]
    assert abs(row["call"] - 10.450584) < 1e-5
    parity = row["call"] - row["put"] - (100 - 100 * math.exp(-0.05))
    assert abs(parity) < 1e-10


def test_bootstrap_source_agreement():
    params = {"source_mu": 0.02, "source_sigma": 0.10, "source_size": 100,
              "resample_size": 50}
    specs = build_plan("bootstrap", 2000, params, 3)
    shards = [run_shard(s) for s in specs]
    agg = aggregate("bootstrap", shards)
    assert agg["source_agreement_all_shards"] is True
    lo, hi = agg["ci_95"]
    assert lo < agg["mean_of_means"] < hi


def test_walk_forward_selection_is_train_only():
    params = {"bars": 400, "train_end": 250, "vol_bps": 12.0, "S0": 100.0,
              "cost_bps": 2.0, "slippage_bps": 1.0,
              "grid": [{"fast": 5, "slow": 20}, {"fast": 10, "slow": 50}],
              "start_window": 0}
    r = run_shard(spec("walk_forward", 5, params))["result"]
    assert r["count"] == 5
    for w in r["windows"]:
        assert w["best_params"] in ({"fast": 5, "slow": 20}, {"fast": 10, "slow": 50})
        assert "train" in w["selection"]


def test_multiple_testing_correction_shrinks():
    mt = multiple_testing({"a": 0.001, "b": 0.04, "c": 0.5})
    assert mt["bonferroni"]["a"] == pytest.approx(0.003)
    assert mt["bonferroni"]["c"] == 1.0
    assert mt["benjamini_hochberg"]["a"] <= 0.003 + 1e-12
    assert "a" in mt["significant_bonferroni"]


def test_kernel_file_byte_identical_mirror():
    mirror = Path(__file__).resolve().parent.parent / "engines" / "quant" / "quant_kernels.py"
    assert mirror.is_file()
    import hashlib
    assert hashlib.sha256(mirror.read_bytes()).hexdigest() == kernel_sha256()


def test_canonical_hash_ignores_placement_metadata():
    # Identical computation on a different host must hash identically:
    # worker hostname/python/machine and compute time are placement.
    s = spec("monte_carlo", 5000, MC)
    a = run_shard(s)
    b = dict(a)
    b["worker"] = {"hostname": "runnervm999", "machine": "x86_64",
                   "python": "3.14.4", "numpy": "2.4.4"}
    b["compute_seconds"] = 999.9
    assert canonical_sha256(a) == canonical_sha256(b)
    # ...but the numbers themselves still bind the hash:
    import json as _j
    c = _j.loads(_j.dumps(a)); c["result"]["sum"] += 1.0
    assert canonical_sha256(a) != canonical_sha256(c)
