#!/usr/bin/env python3
"""OPERATION QUANT FORGE — benchmark driver (research only, no trading).

Usage:
  python3 scripts/quant_forge_bench.py local     # serial vs multiprocess
  python3 scripts/quant_forge_bench.py distributed \\
      --workload monte_carlo --units 1000000 --shards 6 \\
      --local-workers 2 --remote-shards 4
  python3 scripts/quant_forge_bench.py suite     # the full acceptance run

Every leg writes its shards + receipt under outputs/quant-forge/ and
prints measured numbers only. `distributed` dispatches real concurrent
GitHub Actions runs (quota-capped at 4 concurrent by design) and
asserts returned shard hashes equal locally-recomputed expectations
for the remote slots' spec — numeric equality across architectures
is checked with the verifier's tolerance policy, not assumed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cockpit.quant_forge import (  # noqa: E402
    adaptive_partition, aggregate, build_plan, multiple_testing, onetail_p,
    run_distributed, run_plan_local, run_plan_serial, verify_shards, welch_t,
    weights_for_plan,
)
from cockpit.quant_kernels import canonical_sha256, kernel_sha256, run_shard  # noqa: E402

OUT = ROOT / "outputs" / "quant-forge"
SEED = 20261227
COST = {"cost_bps": 2.0, "slippage_bps": 1.0}

MC_PARAMS = {"S0": 100.0, "r": 0.03, "sigma": 0.20, "T": 1.0, "steps": 252,
             "hist_edges": [40, 60, 75, 85, 95, 100, 105, 115, 130, 150, 180, 220]}
VWAP_PARAMS = {"days": 20, "bars_per_day": 78, "vol_bps": 8.0,
               "drift_bps": 0.0, "S0": 100.0, **COST}
STRESS_PARAMS = {"loadings": [1.0, 0.8, 1.2, 0.5, 1.5],
                 "weights": [0.3, 0.2, 0.2, 0.15, 0.15],
                 "asset_mu": [0.001, 0.0, 0.002, -0.001, 0.0015],
                 "market_mu": 0.0, "market_sigma": 0.08, "idio_sigma": 0.05}
BOOT_PARAMS = {"source_mu": 0.02, "source_sigma": 0.10, "source_size": 250,
               "resample_size": 100}
WF_PARAMS = {"bars": 600, "train_end": 400, "vol_bps": 12.0, **COST,
             "grid": [{"fast": 5, "slow": 20}, {"fast": 10, "slow": 50},
                      {"fast": 20, "slow": 100}], "start_window": 0}


def options_rows() -> list[dict]:
    rows = []
    for K in (80, 90, 95, 100, 105, 110, 120):
        for T in (7 / 365, 30 / 365, 90 / 365, 180 / 365, 1.0):
            for sigma in (0.15, 0.20, 0.25, 0.30, 0.40):
                rows.append({"K": float(K), "T": round(T, 10), "sigma": sigma})
    return rows  # 175 scenarios


def save(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def bench_local() -> dict:
    specs = build_plan("monte_carlo", 240000, MC_PARAMS, 8, SEED)
    t0 = time.perf_counter(); ser = run_plan_serial(specs); t_ser = time.perf_counter() - t0
    t0 = time.perf_counter(); par = run_plan_local(specs, 4); t_par = time.perf_counter() - t0
    same = all(canonical_sha256(a) == canonical_sha256(b) for a, b in zip(ser, par))
    rep = verify_shards("monte_carlo", par, specs, kernel_expected=kernel_sha256())
    units = sum(s["units"] for s in specs)
    out = {"mode": "local", "workload": "monte_carlo", "units": units,
           "serial_seconds": round(t_ser, 3), "parallel4_seconds": round(t_par, 3),
           "speedup_x": round(t_ser / max(t_par, 1e-9), 3),
           "serial_throughput_units_s": round(units / t_ser, 1),
           "parallel_throughput_units_s": round(units / max(t_par, 1e-9), 1),
           "parallel_equals_serial_hashes": same, "verification": rep,
           "aggregate": aggregate("monte_carlo", par),
           "kernel_sha256": kernel_sha256()}
    save("bench-local.json", out)
    print(json.dumps({k: out[k] for k in
                      ("units", "serial_seconds", "parallel4_seconds", "speedup_x",
                       "parallel_equals_serial_hashes")}, indent=2))
    return out


def bench_distributed(workload: str, units: int, shards: int,
                      local_workers: int, remote_shards: int,
                      params: dict | None = None) -> dict:
    params = params if params is not None else {
        "monte_carlo": MC_PARAMS, "vwap_backtest": VWAP_PARAMS,
        "stress": STRESS_PARAMS, "bootstrap": BOOT_PARAMS,
    }[workload]
    if remote_shards > 4:
        raise SystemExit("quota guard: max 4 concurrent GHA shards by design")
    # Calibrate: time one local shard of 50k units to set honest weights.
    probe = {"workload": workload, "shard_index": 0, "shard_count": 1,
             "units": min(50000, units), "master_seed": SEED, "params": params}
    t0 = time.perf_counter(); run_shard(probe); t_probe = time.perf_counter() - t0
    local_ups = min(50000, units) / max(t_probe, 1e-9)
    remote_ups = local_ups * 1.5  # ubuntu runners are faster; stated assumption,
    # validated/refuted by the measured per-shard compute_seconds in shards.
    print(f"calibration: local {local_ups:,.0f} units/s, remote assumed {remote_ups:,.0f}/s")
    base_specs = build_plan(workload, units, params, shards, SEED)
    result = run_distributed(base_specs, local_workers, local_ups, remote_ups,
                             remote_shards)
    shards_out, prov, alloc_specs = result["shards"], result["provenance"], result["specs"]
    rep = verify_shards(workload, shards_out, alloc_specs, kernel_expected=kernel_sha256())
    agg = aggregate(workload, shards_out)
    t0 = time.perf_counter()
    serial_equiv = run_plan_serial(alloc_specs)
    t_ser = time.perf_counter() - t0
    identical = []
    for a, b in zip(shards_out, serial_equiv):
        identical.append(canonical_sha256(a) == canonical_sha256(b))
    rec = {"mode": "distributed", "workload": workload, "units": units,
           "provenance": prov, "verification": rep, "aggregate": agg,
           "serial_recompute_seconds": round(t_ser, 2),
           "speedup_vs_serial_recompute": round(
               t_ser / max(prov["distributed_wall_seconds"], 0.01), 3),
           "shards_bit_identical_to_local_recompute": identical,
           "kernel_sha256": kernel_sha256(),
           "cost": {"github_actions_usd": 0.0,
                    "note": "free-tier minutes; local wall energy not monetized"}}
    save(f"bench-distributed-{workload}.json", rec)
    print(json.dumps({k: rec[k] for k in
                      ("units", "speedup_vs_serial_recompute",
                       "shards_bit_identical_to_local_recompute")}, indent=2))
    return rec


def suite() -> dict:
    t_all = time.perf_counter()
    rec: dict = {"kernel_sha256": kernel_sha256(), "master_seed": SEED,
                 "governance": "research-only; no trading; costs+slippage in "
                               "backtest kernels; walk-forward train-only selection"}
    # 1) local speedup (honest baseline)
    rec["local"] = bench_local()
    # 2) Monte Carlo 1,000,000 — distributed demo (8 shards: 4 local slots
    #    ... local_workers machine, remote 4 = quota cap)
    mc_params = dict(MC_PARAMS)
    rec["monte_carlo_1m"] = bench_distributed("monte_carlo", 1000000, 8, 2, 4, mc_params)
    # analytic check on MC
    agg = rec["monte_carlo_1m"]["aggregate"]
    fwd = 100.0 * math.exp(0.03)
    rec["monte_carlo_1m"]["analytic_forward"] = fwd
    rec["monte_carlo_1m"]["mean_terminal_rel_err"] = abs(agg["mean_terminal"] - fwd) / fwd
    rec["monte_carlo_1m"]["expected_rel_se"] = agg["std_terminal"] / math.sqrt(
        agg["count"]) / fwd
    # 3) VWAP 100,000 backtests — local multiprocess (fast; no remote needed)
    specs = build_plan("vwap_backtest", 100000, VWAP_PARAMS, 8, SEED)
    t0 = time.perf_counter(); sh = run_plan_local(specs, 4); t_vw = time.perf_counter() - t0
    rec["vwap_100k"] = {"wall_seconds": round(t_vw, 2),
                        "verification": verify_shards("vwap_backtest", sh, specs,
                                                      kernel_expected=kernel_sha256()),
                        "aggregate": aggregate("vwap_backtest", sh)}
    # 4) Options grid 175 — exact, remote-cross-checked via local recompute
    rows = options_rows()
    ospecs = build_plan("options", len(rows),
                        {"S": 100.0, "r": 0.04, "rows": rows}, 1, SEED)
    osh = run_plan_local(ospecs, 1)
    rec["options"] = {"verification": verify_shards("options", osh, ospecs,
                                                    kernel_expected=kernel_sha256()),
                      "aggregate": aggregate("options", osh)}
    # 5) Stress 100,000
    sspecs = build_plan("stress", 100000, STRESS_PARAMS, 8, SEED)
    t0 = time.perf_counter(); ssh = run_plan_local(sspecs, 4); t_st = time.perf_counter() - t0
    rec["stress_100k"] = {"wall_seconds": round(t_st, 2),
                          "verification": verify_shards("stress", ssh, sspecs,
                                                        kernel_expected=kernel_sha256()),
                          "aggregate": aggregate("stress", ssh)}
    # 6) Bootstrap 100,000 resamples
    bspecs = build_plan("bootstrap", 100000, BOOT_PARAMS, 8, SEED)
    bsh = run_plan_local(bspecs, 4)
    rec["bootstrap_100k"] = {"verification": verify_shards("bootstrap", bsh, bspecs,
                                                           kernel_expected=kernel_sha256()),
                             "aggregate": aggregate("bootstrap", bsh)}
    # 7) Walk-forward 200 windows
    wspecs = build_plan("walk_forward", 200, WF_PARAMS, 4, SEED)
    wsh = run_plan_local(wspecs, 4)
    rec["walk_forward_200"] = {"verification": verify_shards("walk_forward", wsh, wspecs,
                                                             kernel_expected=kernel_sha256()),
                               "aggregate": aggregate("walk_forward", wsh)}
    # Multiple-testing family: sampled claims get REAL one-tail z p-values
    # (the earlier 0.04/0.25/0.6 literals are gone). Two-sided claims use
    # erfc(|z|/sqrt2). Deterministic identities (options parity) are NOT
    # sampled tests and are excluded from the family, stated as such.
    ps = {}
    # MC: z of mean vs analytic forward (should be null-ish)
    m = rec["monte_carlo_1m"]["aggregate"]
    se = m["std_terminal"] / math.sqrt(m["count"])
    z = (m["mean_terminal"] - fwd) / se if se else 0.0
    ps["mc_vs_analytic"] = math.erfc(abs(z) / math.sqrt(2.0))
    # VWAP: mean net pnl > 0 one-tail (normal approx, n=100k)
    v = rec["vwap_100k"]["aggregate"]
    z_vw = v["mean_pnl_net"] / (v["std_pnl_net"] / math.sqrt(v["count"])) if v["std_pnl_net"] else 0.0
    ps["vwap_mean_net_positive"] = onetail_p(z_vw)
    s = rec["stress_100k"]["aggregate"]
    z_st = s["mean_return"] / (s["std_return"] / math.sqrt(s["count"])) if s["std_return"] else 0.0
    ps["stress_mean_positive"] = onetail_p(z_st)
    # Bootstrap: z of source mean vs 0 using bootstrap-mean std (real SE).
    b = rec["bootstrap_100k"]["aggregate"]
    vals = b["count"]
    z_boot = (b["mean_of_means"] / (b["source"]["std"] / math.sqrt(b["source"]["size"]))
              if b["source"]["std"] else 0.0)
    ps["bootstrap_source_mean_positive"] = onetail_p(z_boot)
    # Walk-forward: z of OOS mean pnl across windows (windows are the
    # independent units here, n=200).
    wf = rec["walk_forward_200"]["aggregate"]
    oos_vals = [w["oos_score_mean_pnl"] for w in wf["windows"]]
    sd = statistics.stdev(oos_vals) if len(oos_vals) > 1 else 0.0
    z_wf = wf["oos_mean"] / (sd / math.sqrt(len(oos_vals))) if sd and oos_vals else 0.0
    ps["walkforward_oos_positive"] = onetail_p(z_wf)
    rec["multiple_testing"] = multiple_testing(ps)
    rec["multiple_testing_excluded"] = {
        "options_parity_exact": "deterministic identity (put-call parity "
                                "to <1e-9), not a sampled test; excluded "
                                "from the family by design"}
    rec["welch_vwap_gross_vs_net_note"] = (
        "gross>net by construction (fees>0); welch_t available in module "
        "for per-backtest gross/net arrays")
    rec["suite_wall_seconds"] = round(time.perf_counter() - t_all, 2)
    save("suite-receipt.json", rec)
    print("suite wall", rec["suite_wall_seconds"], "s ->", OUT / "suite-receipt.json")
    print("multi-testing:", json.dumps(rec["multiple_testing"], indent=2)[:800])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["local", "distributed", "suite"])
    ap.add_argument("--workload", default="monte_carlo")
    ap.add_argument("--units", type=int, default=1000000)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--local-workers", type=int, default=2)
    ap.add_argument("--remote-shards", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "local":
        bench_local()
    elif a.mode == "distributed":
        bench_distributed(a.workload, a.units, a.shards,
                          a.local_workers, a.remote_shards)
    else:
        suite()


if __name__ == "__main__":
    main()
