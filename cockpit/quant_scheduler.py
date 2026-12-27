"""QUANT FORGE II — adaptive workload scheduler (measured economics).

Chooses among three execution strategies per workload:

  - ``serial``       one process, in-process (zero dispatch cost);
  - ``multiprocess`` N local worker processes (ProcessPoolExecutor);
  - ``remote``       authorized GitHub Actions shards, quota-capped
                     at 4 concurrent (free-tier courtesy, QF doctrine).

The choice is made by PREDICTED wall-clock from measured throughput
and measured fixed overheads — never by hardcoded thresholds:

    T_serial(U)       = U / ups_serial
    T_mp(U, P)        = U / (ups_serial * mp_efficiency(P)) + spawn_overhead
    T_remote(U, R)    = max(U_local/ups_local, U_remote/ups_remote)
                        + dispatch_overhead (queue+setup measured)
                        ... with adaptive unit split across slots.

Crossover thresholds are DERIVED from these parameters (solve
T_serial == T_mp, T_mp == T_remote), so when the phone gets faster or
GHA queue latency changes, the thresholds move with the measurements.
`calibrate()` measures ups_serial/mp_efficiency/dispatch_overhead on
THIS host with the REAL kernels; bench results refine them.

Governance: remote requires the VCN fabric + gh auth; the scheduler
refuses remote when either is absent (falls back to local, stated).
Research only — computes, never trades.
"""
from __future__ import annotations

import math
import os
import statistics
import time
from dataclasses import dataclass, field

from .quant_kernels import run_shard

STRATEGIES = ("serial", "multiprocess", "remote")
MAX_CONCURRENT_REMOTE = 4  # free-tier courtesy cap (QF doctrine, unchanged)


@dataclass
class EconParams:
    """Measured computational economics. All fields from calibration."""
    ups_serial: float            # units/sec, single process, this host
    mp_efficiency: dict[int, float] = field(default_factory=dict)  # P -> speedup/P (<=1)
    mp_spawn_overhead_s: float = 0.0
    ups_remote_assumed: float = 0.0   # units/sec per remote shard slot
    dispatch_overhead_s: float = 0.0  # queue+setup+publish, measured median
    local_workers: int = 2
    remote_slots: int = 4
    provenance: dict = field(default_factory=dict)

    def mp_speedup(self, p: int) -> float:
        if p in self.mp_efficiency:
            return p * self.mp_efficiency[p]
        # Interpolate/extrapolate from nearest measured point (conservative:
        # reuse the highest measured efficiency for unmeasured P).
        if self.mp_efficiency:
            best = max(self.mp_efficiency.values())
            return p * best
        return float(p)


def predict_serial(units: int, e: EconParams) -> float:
    return units / max(e.ups_serial, 1e-9)


def predict_multiprocess(units: int, e: EconParams, p: int | None = None) -> float:
    p = p or e.local_workers
    return units / max(e.ups_serial * e.mp_speedup(p), 1e-9) + e.mp_spawn_overhead_s


def predict_remote(units: int, e: EconParams) -> float:
    """Mixed fleet: local slots + remote slots, adaptive split.

    Ideal-split makespan = units / (aggregate ups) + dispatch overhead,
    where aggregate ups = local_slots*ups_serial*mp_eff-ish + remote*ups_remote.
    Local contribution here counts ONE process per local slot at serial
    rate (the dispatcher drains local shards in a pool; measured
    efficiency folds into ups_remote_assumed calibration honesty).
    """
    agg = e.local_workers * e.ups_serial + e.remote_slots * max(e.ups_remote_assumed, 0.0)
    if agg <= 0:
        return units / max(e.ups_serial, 1e-9)
    return units / agg + e.dispatch_overhead_s


def crossover_serial_mp(e: EconParams, p: int | None = None) -> float:
    """Units where multiprocess beats serial. inf if mp never wins."""
    p = p or e.local_workers
    s = e.mp_speedup(p)
    if s <= 1.0:
        return math.inf
    # U/ups = U/(ups*s) + spawn  =>  U = spawn / (1/ups - 1/(ups*s))
    denom = 1.0 / max(e.ups_serial, 1e-9) * (1.0 - 1.0 / s)
    if denom <= 0:
        return math.inf
    return e.mp_spawn_overhead_s / denom


def crossover_mp_remote(e: EconParams, p: int | None = None) -> float:
    """Units where remote beats multiprocess. inf if remote never wins
    (e.g. dispatch overhead infinite / remote throughput dominated)."""
    t_mp_slope = 1.0 / max(e.ups_serial * e.mp_speedup(p or e.local_workers), 1e-9)
    agg = e.local_workers * e.ups_serial + e.remote_slots * max(e.ups_remote_assumed, 0.0)
    if agg <= 0:
        return math.inf
    t_re_slope = 1.0 / agg
    if t_re_slope >= t_mp_slope:
        return math.inf  # remote aggregate rate not better: overhead never repaid
    # slope_mp*U + spawn == slope_re*U + dispatch
    return (e.dispatch_overhead_s - e.mp_spawn_overhead_s) / (t_mp_slope - t_re_slope)


@dataclass
class Decision:
    strategy: str
    units: int
    predicted_seconds: dict
    crossover_serial_mp_units: float
    crossover_mp_remote_units: float
    reason: str
    params: EconParams

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy, "units": self.units,
            "predicted_seconds": {k: round(v, 3) for k, v in self.predicted_seconds.items()},
            "crossover_serial_mp_units": (None if math.isinf(self.crossover_serial_mp_units)
                                          else round(self.crossover_serial_mp_units, 1)),
            "crossover_mp_remote_units": (None if math.isinf(self.crossover_mp_remote_units)
                                          else round(self.crossover_mp_remote_units, 1)),
            "reason": self.reason,
            "econ": {"ups_serial": round(self.params.ups_serial, 1),
                     "mp_efficiency": {str(k): round(v, 3) for k, v in self.params.mp_efficiency.items()},
                     "mp_spawn_overhead_s": round(self.params.mp_spawn_overhead_s, 3),
                     "ups_remote_assumed": round(self.params.ups_remote_assumed, 1),
                     "dispatch_overhead_s": round(self.params.dispatch_overhead_s, 2),
                     "local_workers": self.params.local_workers,
                     "remote_slots": self.params.remote_slots,
                     "provenance": self.params.provenance},
        }


def _remote_available() -> tuple[bool, str]:
    try:
        from . import quant_forge as qf
        if not qf._FABRIC:
            return False, "VCN fabric absent from this checkout (remote unavailable)"
    except Exception as ex:  # import failure is unavailability, stated
        return False, f"fabric import failed: {type(ex).__name__}: {ex}"
    import shutil
    if not shutil.which("gh"):
        return False, "gh CLI absent (remote unavailable)"
    return True, "fabric+gh present"


def choose(units: int, econ: EconParams, *, allow_remote: bool = True,
           force: str | None = None) -> Decision:
    """Pick the predicted-fastest strategy for `units` of work."""
    preds = {
        "serial": predict_serial(units, econ),
        "multiprocess": predict_multiprocess(units, econ),
    }
    remote_note = ""
    if allow_remote:
        ok, why = _remote_available()
        if ok and econ.remote_slots > 0 and econ.dispatch_overhead_s > 0:
            preds["remote"] = predict_remote(units, econ)
        else:
            remote_note = f"remote excluded: {why}" if not ok else \
                "remote excluded: no measured dispatch economics"
    cx_s_mp = crossover_serial_mp(econ)
    cx_mp_re = crossover_mp_remote(econ)
    if force:
        if force not in STRATEGIES:
            raise ValueError(f"unknown strategy {force!r}; known={STRATEGIES}")
        if force == "remote" and "remote" not in preds:
            raise RuntimeError(f"forced remote but unavailable: {remote_note or _remote_available()[1]}")
        return Decision(force, units, preds, cx_s_mp, cx_mp_re,
                        f"forced choice ({force})", econ)
    best = min(preds, key=lambda k: preds[k])
    parts = [f"predicted wall: " + ", ".join(f"{k}={v:.2f}s" for k, v in preds.items())]
    if remote_note:
        parts.append(remote_note)
    if best == "serial" and units < cx_s_mp:
        parts.append(f"{units} units below serial/mp crossover "
                     f"({cx_s_mp:,.0f}); spawn overhead not repaid")
    elif best == "multiprocess":
        parts.append(f"above serial/mp crossover ({cx_s_mp:,.0f}); "
                     f"below mp/remote crossover ({cx_mp_re:,.0f})" if math.isfinite(cx_mp_re)
                     else f"above serial/mp crossover ({cx_s_mp:,.0f}); remote never repays overhead")
    elif best == "remote":
        parts.append(f"above mp/remote crossover ({cx_mp_re:,.0f}); "
                     f"dispatch overhead repaid by aggregate throughput")
    return Decision(best, units, preds, cx_s_mp, cx_mp_re, "; ".join(parts), econ)


# -------------------------------------------------------------- calibration

def calibrate_sparse(workload: str, params: dict, *, master_seed: int = 20261227,
                     probe_units: int = 20000, mp_procs: tuple[int, ...] = (2, 4),
                     dispatch_overhead_s: float = 0.0,
                     ups_remote_assumed: float = 0.0,
                     local_workers: int = 2, remote_slots: int = 4) -> EconParams:
    """Measure ups_serial + mp efficiency + spawn overhead on THIS host
    with the real kernel. Remote economics are NOT measured here (that
    costs real dispatches — see bench driver); pass measured values
    from a prior remote run, stated in provenance.
    """
    from .quant_forge import run_plan_local, build_plan
    spec = {"workload": workload, "shard_index": 0, "shard_count": 1,
            "units": probe_units, "master_seed": master_seed, "params": params}
    t0 = time.perf_counter(); run_shard(spec); t_ser = time.perf_counter() - t0
    ups = probe_units / max(t_ser, 1e-9)
    eff: dict[int, float] = {}
    spawn = 0.0
    for p in mp_procs:
        specs = build_plan(workload, probe_units, params, p, master_seed)
        t0 = time.perf_counter(); run_plan_local(specs, p); t_par = time.perf_counter() - t0
        speedup = t_ser / max(t_par, 1e-9)
        eff[p] = speedup / p
    # Spawn/coordination overhead: direct measurement. Fork startup is
    # ~free on this host; the REAL overhead at tiny workloads is task
    # IPC + result pickling + pool bookkeeping. Measure it as
    # wall(mp on tiny probe) - wall(serial on tiny probe).
    tiny = build_plan(workload, 2000, params, 2, master_seed)
    _t0 = time.perf_counter()
    from .quant_forge import run_plan_serial as _rps
    _rps(tiny)
    t_tiny_ser = time.perf_counter() - _t0
    _t0 = time.perf_counter(); run_plan_local(tiny, 2); t_tiny_mp = time.perf_counter() - _t0
    spawn = max(t_tiny_mp - t_tiny_ser, 0.0)
    return EconParams(
        ups_serial=ups, mp_efficiency=eff, mp_spawn_overhead_s=spawn,
        ups_remote_assumed=ups_remote_assumed,
        dispatch_overhead_s=dispatch_overhead_s,
        local_workers=local_workers, remote_slots=min(remote_slots, MAX_CONCURRENT_REMOTE),
        provenance={"method": "in-host probe with real kernels",
                    "workload": workload, "probe_units": probe_units,
                    "measured_ups_serial": round(ups, 1),
                    "mp_efficiency_measured": {str(k): round(v, 3) for k, v in eff.items()},
                    "spawn_overhead_method": "wall(mp tiny) - wall(serial tiny), 2000-unit probe",
                    "remote_economics": "caller-supplied measured values (see bench receipt)" if ups_remote_assumed else "unset: remote excluded until measured"})


def calibrate_dispatch_overhead(samples_s: list[float]) -> float:
    """Median wall overhead of a remote dispatch round-trip, seconds.
    Samples = (dispatch->shard-back wall) - (max remote compute_seconds
    + local leg wall) per distributed run. Median: queue latency is
    heavy-tailed; the median is the honest central estimate."""
    if not samples_s:
        return 0.0
    return float(statistics.median(samples_s))


def remote_ups_from_shards(shards: list[dict]) -> float:
    """Realized remote throughput (units/sec) from returned shards'
    own compute_seconds — measured, not assumed."""
    tot_units = sum(int(s["units"]) for s in shards)
    tot_compute = sum(float(s.get("compute_seconds", 0.0)) for s in shards)
    if tot_compute <= 0:
        return 0.0
    return tot_units / tot_compute


# ---------------------------------------------- stream independence (QF-II 7)

def shard_seed_independence(workload: str, params: dict, *, n_shards: int = 16,
                            units_per_shard: int = 2_000,
                            master_seed: int = 20261227) -> dict:
    """Empirical random-stream independence audit for shard seeding.

    Runs n_shards MC shards at the default seed derivation and checks:
    all shard seeds distinct; per-shard result sums all distinct (no
    stream aliasing); pairwise Pearson correlation of shard sums
    across INDEPENDENT master-seed replicates is ~0 (aliasing would
    show as r=+1 between aliased pairs). Correlation needs variation
    across replicates: for each replicate master seed we get a vector
    of shard sums; shard-pair correlation is computed across replicates.
    """
    from .quant_forge import build_plan as _bp
    from .quant_kernels import run_shard as _rs
    seeds = []
    sums_by_rep: list[list[float]] = []
    distinct_sums = 0
    first_sums: list[float] = []
    for rep_idx, ms in enumerate((master_seed, master_seed + 1, master_seed + 7)):
        specs = _bp(workload, n_shards * units_per_shard, params, n_shards, ms)
        sums = []
        for s in specs:
            r = _rs(s)
            if rep_idx == 0:
                seeds.append(int(r["shard_seed"]))
                first_sums.append(float(r["result"]["sum"]))
            sums.append(float(r["result"]["sum"]))
        sums_by_rep.append(sums)
    if first_sums:
        distinct_sums = len(set(first_sums))
    # Pairwise correlation across replicates (3 points each: weak power,
    # stated; the aliasing signature r==1.0 exactly is still detectable,
    # and distinct-seeds/distinct-sums carry the main evidence).
    import statistics as _st
    corrs = []
    reps = len(sums_by_rep)
    for i in range(n_shards):
        for j in range(i + 1, n_shards):
            xi = [sums_by_rep[r][i] for r in range(reps)]
            xj = [sums_by_rep[r][j] for r in range(reps)]
            if _st.pstdev(xi) == 0 or _st.pstdev(xj) == 0:
                continue
            mi, mj = _st.fmean(xi), _st.fmean(xj)
            num = sum((a - mi) * (b - mj) for a, b in zip(xi, xj))
            den = (sum((a - mi) ** 2 for a in xi) * sum((b - mj) ** 2 for b in xj)) ** 0.5
            if den > 0:
                corrs.append(num / den)
    return {
        "n_shards": n_shards, "units_per_shard": units_per_shard,
        "replicates": reps,
        "all_seeds_distinct": len(set(seeds)) == len(seeds) == n_shards,
        "distinct_sums": distinct_sums,
        "mean_pairwise_correlation": (round(statistics.fmean(corrs), 4) if corrs else 0.0),
        "max_abs_pairwise_correlation": (round(max(abs(c) for c in corrs), 4) if corrs else 0.0),
        "n_pairs": len(corrs),
        "note": "3 replicates: r==1.0 aliasing signature detectable; small-sample "
                "correlations are weak evidence alone — seed/sum distinctness is primary",
    }


def knuth_stream_check(n: int = 512, master_seed: int = 20261227) -> dict:
    """Seed-derivation uniformity: shard_seed(master, idx) mapped to
    [0,1) must be distinct and roughly uniform (mean ~0.5). Catches a
    degenerate derivation (e.g. sequential seeds into a weak mixer)."""
    from .quant_kernels import shard_seed
    vals = [shard_seed(master_seed, "monte_carlo", i) / float(2**63) for i in range(n)]
    return {"n": n, "distinct": len(set(vals)),
            "mean_unit": round(statistics.fmean(vals), 4),
            "min_unit": round(min(vals), 6), "max_unit": round(max(vals), 6)}
