"""OPERATION QUANT FORGE — governed quantitative research control plane.

Repurposes the demonstrated BlackForge distributed-computation
architecture (VCN spool + VSN content-addressed artifacts +
deterministic sharding + concurrent GitHub Actions workers) into a
quantitative research engine:

  - Monte Carlo (1,000,000 paths), VWAP backtests (100,000),
    Black-Scholes options grids, portfolio stress (100,000),
    bootstrap confidence, walk-forward optimization — each split
    into deterministic, seeded, mergeable shards;
  - local shards run in real worker processes (recorded speedup);
  - remote shards run as concurrent GitHub Actions runs
    (``quant-shard`` workflow kind), quota-capped;
  - aggregation re-verifies every shard hash, asserts zero missing /
    zero duplicate shards, and fuses mergeable summaries exactly.

Governance (enforced in code, not just prose): deterministic seeds;
strict out-of-sample validation in walk-forward; transaction costs +
slippage inside every backtest kernel; multiple-testing correction
(Bonferroni + Benjamini-Hochberg) reported alongside raw p-values;
NO autonomous trading — this module computes and publishes receipts,
it never routes an order. Research authorization only; execution
authority is unchanged by anything here.

Honest accounting: GHA minutes are free-tier ($0) and so reported;
local wall-clock is energy from wall time, never converted to fake
dollars. Simulated profitability is NEVER presented as market edge.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

try:  # phone fabric (VCN spool present)
    from . import virtual_compute as vc
    from .github_actions_worker import register_handler as _reg_gha
    from .storage_interface import resolve
    _reg_gha()  # github-actions kind available to the local worker drain
    _FABRIC = True
except ImportError:  # clean checkout (CI main / fresh clone): kernels only
    vc = None  # type: ignore[assignment]
    _FABRIC = False

from .quant_kernels import KERNELS, canonical_sha256, run_shard, shard_seed  # noqa: E402,F401

MAX_CONCURRENT_GHA = 4   # free-tier courtesy cap, by design (BlackForge doctrine)
DEFAULT_MASTER_SEED = 20261227


# -------------------------------------------------------------- partition

def weights_for_plan(n_local: int, n_remote: int,
                     local_units_per_sec: float,
                     remote_units_per_sec: float) -> list[float]:
    """Per-slot weights: first `n_local` are local slots, rest remote."""
    w = []
    for i in range(n_local + n_remote):
        w.append(local_units_per_sec if i < n_local else remote_units_per_sec)
    return w


def adaptive_partition(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder split of `total` units proportional to weights."""
    if not weights or any(w <= 0 for w in weights) or total <= 0:
        raise ValueError("need positive weights and total")
    s = sum(weights)
    raw = [total * w / s for w in weights]
    out = [int(math.floor(x)) for x in raw]
    rem = total - sum(out)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in order[:rem]:
        out[i] += 1
    if any(n < 0 for n in out):
        raise ValueError("partition produced negative shard")
    return out


def build_plan(workload: str, total_units: int, params: dict,
               shard_count: int, master_seed: int = DEFAULT_MASTER_SEED) -> list[dict]:
    """Deterministic spec list. Queue order preserved after any split.

    Per-shard params are SLICED, never copied verbatim:
      - ``options`` carries ``params["rows"]``; shard i gets rows[i::]
        contiguous slice and ``units`` = slice length (the kernel
        raises on rows/units mismatch, so a verbatim copy would fail
        loudly on every multi-shard options plan);
      - ``walk_forward`` seeds each window by GLOBAL window index
        (kernel: ``params["start_window"]`` + position), so shard i
        gets ``start_window`` = units before it. Copying params
        verbatim made every shard regenerate windows 0..k-1
        (100k suite would have counted 50 windows 4x) — caught
        live 2026-12-27, regression-tested.
    All other workloads are unit-homogeneous: params shared, units
    split by largest remainder.
    """
    if shard_count < 1:
        raise ValueError("shard_count >= 1")
    if workload == "options":
        rows = list(params.get("rows") or [])
        if len(rows) != total_units:
            raise ValueError(f"options: len(rows)={len(rows)} != total_units={total_units}")
        sizes = adaptive_partition(total_units, [1.0] * shard_count)
        specs, at = [], 0
        for i, n in enumerate(sizes):
            p = dict(params); p["rows"] = rows[at:at + n]; at += n
            specs.append({"workload": workload, "shard_index": i,
                          "shard_count": shard_count, "units": n,
                          "master_seed": master_seed, "params": p})
        return specs
    sizes = adaptive_partition(total_units, [1.0] * shard_count)
    specs, at = [], int((params or {}).get("start_window", 0))
    for i, n in enumerate(sizes):
        p = dict(params)
        if workload == "walk_forward":
            p["start_window"] = at
        at += n
        specs.append({"workload": workload, "shard_index": i,
                      "shard_count": shard_count, "units": n,
                      "master_seed": master_seed, "params": p})
    return specs


def stage_specs(specs: list[dict], sizes: list[int]) -> list[dict]:
    """Reslice a built plan to new per-slot sizes, preserving per-shard
    params semantics (options rows re-sliced in queue order;
    walk_forward start_window offset recomputed). Replaces the old
    ``{**specs[0], ...}`` rebuild in run_distributed, which silently
    gave every slot shard 0's params. Pure data transform.
    """
    if not specs:
        raise ValueError("no specs to stage")
    workload = specs[0]["workload"]
    total = sum(int(s["units"]) for s in specs)
    if sum(sizes) != total:
        raise ValueError(f"stage sizes {sizes} sum != plan total {total}")
    rows: list | None = None
    if workload == "options":
        rows = [r for s in sorted(specs, key=lambda x: x["shard_index"])
                for r in (s["params"].get("rows") or [])]
        if len(rows) != total:
            raise ValueError(f"options rows {len(rows)} != units {total}")
    base_at = int(specs[0]["params"].get("start_window", 0))
    out, at = [], 0
    for i, n in enumerate(sizes):
        p = dict(specs[0]["params"])
        if rows is not None:
            p["rows"] = rows[at:at + n]
        if workload == "walk_forward":
            p["start_window"] = base_at + at
        at += n
        out.append({**specs[0], "shard_index": i, "shard_count": len(sizes),
                    "units": n, "params": p})
    return out


# -------------------------------------------------------- local execution

def _run_local_worker(args) -> dict:
    """Process entry: run one shard in a real worker process."""
    spec, slot = args
    t0 = time.perf_counter()
    out = run_shard(spec)
    out["_slot"] = slot
    out["_wall_seconds"] = round(time.perf_counter() - t0, 4)
    return out


def _pool_ctx():
    """Prefer fork start-method: workers inherit the parent image, so
    no __main__ re-import happens (forkserver dies painfully when the
    driver runs from stdin or an unimportable path — observed live)."""
    import multiprocessing as _mp
    if "fork" in _mp.get_all_start_methods():
        return _mp.get_context("fork")
    return _mp.get_context()


def run_plan_local(specs: list[dict], workers: int) -> list[dict]:
    """Execute all specs concurrently in `workers` processes."""
    tagged = [(spec, i % max(1, workers)) for i, spec in enumerate(specs)]
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=_pool_ctx()) as ex:
        shards = list(ex.map(_run_local_worker, tagged))
    return shards


def run_plan_serial(specs: list[dict]) -> list[dict]:
    return [run_shard(spec) for spec in specs]


# ------------------------------------------------------- remote dispatch

def _claim_remote_thread(jid: str, worker_id: str) -> None:
    """Mirror of distributed_render's threaded remote claim."""
    from .virtual_compute import HANDLERS, _Ctx, _claim_job, _job_dir
    import shutil as _sh
    if not _claim_job(jid, worker_id):
        return
    job = vc.get_job(jid)
    workdir = _job_dir(jid) / "work"
    if workdir.exists():
        _sh.rmtree(workdir)
    workdir.mkdir(parents=True)
    ctx = _Ctx(job, workdir)
    try:
        summary, extra = HANDLERS[job["kind"]](ctx)
        artifacts = sorted(p.name for p in ctx.out.iterdir() if p.is_file())
        (ctx.out / "results.json").write_text(json.dumps({
            "job_id": jid, "kind": job["kind"], "summary": summary,
            "extra": extra, "artifacts": artifacts, "worker_id": worker_id}, indent=2))
        oh = vc._publish_result(ctx.out, jid)
        result = {"status": "done", "job_id": jid, "kind": job["kind"],
                  "worker_id": worker_id, "summary": summary, "extra": extra,
                  "artifacts": artifacts, "output_handle": oh,
                  "published": oh is not None, "verified": None,
                  "finished_at": time.time()}
        if oh:
            _sh.rmtree(workdir, ignore_errors=True)
    except Exception as e:
        result = {"status": "failed", "job_id": jid, "kind": job.get("kind"),
                  "worker_id": worker_id, "error": f"{type(e).__name__}: {e}",
                  "finished_at": time.time()}
    vc._atomic_write_json(_job_dir(jid) / "result.json", result)


def _read_shard_json_from_handle(handle: str) -> dict | None:
    """Resolve a published job asset and read shard[-N].json from it."""
    import tarfile
    asset = resolve(handle)
    with tarfile.open(asset.archive_path, "r:zst") as tf:
        for m in tf.getmembers():
            base = Path(m.name).name  # members nest as out/gh-artifacts/shard0.json
            if m.isfile() and base.startswith("shard") and base.endswith(".json"):
                f = tf.extractfile(m)
                if f is not None:
                    return json.loads(f.read().decode())
    return None


def _require_fabric() -> None:
    if not _FABRIC:
        raise RuntimeError("VCN fabric (cockpit.virtual_compute) not present in "
                           "this checkout; remote/local dispatch requires the "
                           "phone spool environment")


def dispatch_remote_shards(specs: list[dict], worker_id: str,
                           wait_timeout: int = 3600) -> list[dict]:
    """Dispatch every spec as a concurrent GHA run; return shard dicts."""
    _require_fabric()
    worker = vc.LocalWorker(worker_id)
    worker.register()
    job_ids: list[str] = []
    for spec in specs:
        jid = vc.submit_job(
            "github-actions",
            payload={"workload_kind": "quant-shard", "workload": spec,
                     "wait_timeout": wait_timeout},
            needs={"capabilities": ["github-actions"]},
            title=f"qf-{spec['workload']}-shard{spec['shard_index']}")
        job_ids.append(jid)
    threads = []
    for jid in job_ids:
        t = threading.Thread(target=_claim_remote_thread, args=(jid, worker_id), daemon=True)
        t.start()
        threads.append(t)
    deadline = time.time() + wait_timeout + 600
    while time.time() < deadline:
        if all(vc.get_job(j)["status"] in ("done", "failed") for j in job_ids):
            break
        time.sleep(5)
    shards, failures = [], []
    for spec, jid in zip(specs, job_ids):
        job = vc.get_job(jid)
        if job["status"] != "done":
            failures.append({"shard_index": spec["shard_index"], "job_id": jid,
                             "error": (job.get("result") or {}).get("error", "unknown")})
            continue
        handle = (job.get("result") or {}).get("output_handle")
        shard = _read_shard_json_from_handle(handle) if handle else None
        if shard is None:
            failures.append({"shard_index": spec["shard_index"], "job_id": jid,
                             "error": "no shard json in published asset"})
            continue
        shard["_job_id"] = jid
        shard["_where"] = "github-actions"
        shards.append(shard)
    if failures:
        raise RuntimeError(f"remote shard failures: {failures}")
    return shards


def run_distributed(specs: list[dict], local_workers: int,
                    local_units_per_sec: float, remote_units_per_sec: float,
                    n_remote_shards: int, wait_timeout: int = 3600) -> dict:
    """Concurrent mixed execution: local processes + threaded GHA dispatch."""
    _require_fabric()
    n_local_slots = max(1, int(local_workers))
    weights = weights_for_plan(n_local_slots, n_remote_shards,
                               local_units_per_sec, remote_units_per_sec)
    sizes = adaptive_partition(sum(s["units"] for s in specs), weights)
    # Reslice preserving per-shard params (rows / start_window); the old
    # {**specs[0]} rebuild handed every slot shard 0's params.
    alloc = stage_specs(specs, sizes)
    local_specs = alloc[:n_local_slots]
    remote_specs = alloc[n_local_slots:]
    t0 = time.perf_counter()
    remote_box: dict = {}

    def _remote():
        try:
            remote_box["shards"] = dispatch_remote_shards(remote_specs,
                                                          "qf-dispatcher", wait_timeout)
        except Exception as e:  # surfaced after local join; never swallowed
            remote_box["error"] = f"{type(e).__name__}: {e}"

    threads = []
    if remote_specs:
        t = threading.Thread(target=_remote, daemon=True)
        t.start()
        threads.append(t)
    local_shards = run_plan_local(local_specs, n_local_slots) if local_specs else []
    for s in local_shards:
        s["_where"] = "android-local"
    for t in threads:
        t.join(timeout=wait_timeout + 900)
    if "error" in remote_box:
        raise RuntimeError(f"remote leg failed: {remote_box['error']}")
    wall = time.perf_counter() - t0
    shards = sorted(local_shards + remote_box.get("shards", []),
                    key=lambda s: s["shard_index"])
    prov = {
        "allocations": [{"shard_index": a["shard_index"], "units": a["units"],
                         "where": "android-local" if i < n_local_slots else "github-actions"}
                        for i, a in enumerate(alloc)],
        "local_units_per_sec_assumed": local_units_per_sec,
        "remote_units_per_sec_assumed": remote_units_per_sec,
        "distributed_wall_seconds": round(wall, 2),
    }
    return {"shards": shards, "provenance": prov, "specs": alloc}


# ------------------------------------------------------------- aggregation

def _mean_std(count: int, total: float, sumsq: float) -> tuple[float, float]:
    mean = total / count if count else 0.0
    var = (sumsq - count * mean * mean) / (count - 1) if count > 1 else 0.0
    return mean, math.sqrt(max(var, 0.0))


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos)); hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def aggregate(workload: str, shards: list[dict]) -> dict:
    """Fuse mergeable shard summaries. Hashes MUST already be verified."""
    if not shards:
        raise ValueError("no shards to aggregate")
    idxs = sorted(s["shard_index"] for s in shards)
    total_units = sum(int(s["units"]) for s in shards)
    if workload == "monte_carlo":
        r0 = shards[0]["result"]
        count = sum(s["result"]["count"] for s in shards)
        tot = sum(s["result"]["sum"] for s in shards)
        ss = sum(s["result"]["sumsq"] for s in shards)
        mean, std = _mean_std(count, tot, ss)
        hist = [sum(c) for c in zip(*[s["result"]["hist_counts"] for s in shards])]
        r = float(r0.get("r", 0.0)); T = None
        return {"workload": workload, "shards": len(shards), "total_units": total_units,
                "count": count, "mean_terminal": mean, "std_terminal": std,
                "min": min(s["result"]["min"] for s in shards),
                "max": max(s["result"]["max"] for s in shards),
                "hist_counts": hist, "hist_edges": r0["hist_edges"],
                "antithetic": all(s["result"].get("antithetic") for s in shards),
                "analytic_forward_hint": "mean vs S0*exp(r*T) checked by verifier "
                                          "against spec params (params in receipt)"}
    if workload == "vwap_backtest":
        vals: list[float] = []
        for s in shards:
            vals += list(s["result"]["pnl_net"])
        vals.sort()
        n = len(vals)
        win_total = sum(int(s["result"]["win_count"]) for s in shards)
        mean = statistics.fmean(vals) if vals else 0.0
        std = statistics.stdev(vals) if n > 1 else 0.0
        return {"workload": workload, "shards": len(shards), "total_units": total_units,
                "count": n, "mean_pnl_net": mean, "std_pnl_net": std,
                "win_rate": win_total / n if n else 0.0,
                "quantiles": {"p01": _quantile(vals, 0.01), "p05": _quantile(vals, 0.05),
                              "p50": _quantile(vals, 0.50), "p95": _quantile(vals, 0.95),
                              "p99": _quantile(vals, 0.99)},
                "pnl_gross_sum": sum(s["result"].get("pnl_gross_sum", 0.0) for s in shards),
                "fees_sum": sum(s["result"].get("fees_sum", 0.0) for s in shards),
                "trades_total": sum(int(s["result"].get("trades_total", 0)) for s in shards),
                "cost_bps": shards[0]["result"].get("cost_bps"),
                "slippage_bps": shards[0]["result"].get("slippage_bps"),
                "interpretation": "simulated mean-reversion on synthetic GBM paths; "
                                  "net of costs+slippage; NOT evidence of market edge"}
    if workload == "options":
        rows: list[dict] = []
        for s in sorted(shards, key=lambda x: x["shard_index"]):
            rows += list(s["result"]["rows"])
        return {"workload": workload, "shards": len(shards), "total_units": total_units,
                "count": len(rows), "rows": rows,
                "note": "closed-form Black-Scholes; no RNG; verifier recomputes "
                        "every row (put-call parity + independent d1/d2)"}
    if workload == "stress":
        vals: list[float] = []
        for s in shards:
            vals += list(s["result"]["portfolio_returns"])
        vals.sort()
        n = len(vals)
        mean = statistics.fmean(vals) if vals else 0.0
        std = statistics.stdev(vals) if n > 1 else 0.0
        return {"workload": workload, "shards": len(shards), "total_units": total_units,
                "count": n, "mean_return": mean, "std_return": std,
                "quantiles": {"p01": _quantile(vals, 0.01), "p05": _quantile(vals, 0.05),
                              "p50": _quantile(vals, 0.50), "p95": _quantile(vals, 0.95),
                              "p99": _quantile(vals, 0.99)},
                "asset_means_first_shard": shards[0]["result"].get("asset_means"),
                "weights_sum": shards[0]["result"].get("weights_sum")}
    if workload == "bootstrap":
        vals: list[float] = []
        for s in shards:
            vals += list(s["result"]["means"])
        vals.sort()
        src = shards[0]["result"]["source"]
        agree = all(s["result"]["source"] == src for s in shards)
        return {"workload": workload, "shards": len(shards), "total_units": total_units,
                "count": len(vals), "source": src, "source_agreement_all_shards": agree,
                "ci_95": [_quantile(vals, 0.025), _quantile(vals, 0.975)],
                "ci_99": [_quantile(vals, 0.005), _quantile(vals, 0.995)],
                "mean_of_means": statistics.fmean(vals) if vals else 0.0}
    if workload == "walk_forward":
        wins: list[dict] = []
        for s in sorted(shards, key=lambda x: x["shard_index"]):
            wins += list(s["result"]["windows"])
        oos = sorted(w["oos_score_mean_pnl"] for w in wins)
        return {"workload": workload, "shards": len(shards), "total_units": total_units,
                "count": len(wins), "windows": wins,
                "oos_mean": statistics.fmean(oos) if oos else 0.0,
                "oos_median": _quantile(oos, 0.5),
                "oos_win_rate": (sum(1 for x in oos if x > 0) / len(oos)) if oos else 0.0,
                "selection_note": "parameters chosen on train bars only; OOS bars "
                                  "never touched selection (see kernel docstring)"}
    raise ValueError(f"unknown workload {workload!r}")


# ------------------------------------------------------------ verification

def verify_shards(workload: str, shards: list[dict], expected_specs: list[dict],
                  kernel_expected: str | None = None) -> dict:
    """Independent structural verification of a shard set.

    Asserts: exact index set (0 missing, 0 duplicate), kernel identity,
    per-shard self-hash, spec binding (seed/units/params digest),
    result count == spec units. Returns a report; raises ValueError
    on any structural failure (loud, never a quiet pass).
    """
    problems: list[str] = []
    idxs = [s["shard_index"] for s in shards]
    expected_idxs = sorted(s["shard_index"] for s in expected_specs)
    if sorted(idxs) != expected_idxs:
        problems.append(f"index set mismatch: got {sorted(idxs)} want {expected_idxs}")
    if len(set(idxs)) != len(idxs):
        problems.append("duplicate shard indices present")
    spec_by_idx = {s["shard_index"]: s for s in expected_specs}
    for s in shards:
        i = s["shard_index"]
        if s.get("workload") != workload:
            problems.append(f"shard {i}: workload mismatch")
        if canonical_sha256(s) != s.get("shard_sha256"):
            problems.append(f"shard {i}: self-hash mismatch (tampered/merged wrong)")
        if kernel_expected and s.get("kernel_sha256") != kernel_expected:
            problems.append(f"shard {i}: kernel sha drift {s.get('kernel_sha256','')[:12]} "
                            f"!= {kernel_expected[:12]}")
        exp = spec_by_idx.get(i)
        if exp is None:
            continue
        if int(exp["units"]) != int(s["units"]):
            problems.append(f"shard {i}: units {s['units']} != spec {exp['units']}")
        exp_seed = shard_seed(int(exp["master_seed"]), workload, i)
        if int(exp_seed) != int(s.get("shard_seed", -1)):
            problems.append(f"shard {i}: seed drift")
        want = hashlib.sha256(json.dumps(exp.get("params") or {},
                                         sort_keys=True).encode()).hexdigest()
        if s.get("params_digest") != want:
            problems.append(f"shard {i}: params digest mismatch")
        cnt = s["result"].get("count")
        if workload == "options":
            cnt = len(s["result"].get("rows", []))
        if cnt != int(s["units"]):
            problems.append(f"shard {i}: result count {cnt} != units {s['units']}")
    rep = {"workload": workload, "shards": len(shards),
           "indices": sorted(idxs), "problems": problems,
           "ok": not problems,
           "total_units": sum(int(s["units"]) for s in shards),
           "where": sorted({s.get("_where", s.get("worker", {}).get("hostname", "?"))
                            for s in shards})}
    if problems:
        raise ValueError(f"QUANT FORGE verification failed: {problems}")
    return rep


def bh_fdr(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (monotone step-up)."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        val = min(running, pvalues[i] * m / rank)
        adj[i] = val
        running = val
    return [min(1.0, x) for x in adj]


def multiple_testing(ps: dict[str, float], alpha: float = 0.05) -> dict:
    """Bonferroni + BH-FDR correction over a family of tests."""
    names = list(ps)
    raw = [ps[n] for n in names]
    m = max(1, len(raw))
    bonf = {n: min(1.0, p * m) for n, p in zip(names, raw)}
    bh_vals = bh_fdr(raw)
    bh = dict(zip(names, bh_vals))
    return {"family_size": m, "alpha": alpha,
            "raw": ps, "bonferroni": bonf, "benjamini_hochberg": bh,
            "significant_bonferroni": [n for n, p in bonf.items() if p < alpha],
            "significant_bh": [n for n, p in bh.items() if p < alpha]}


def welch_t(a: list[float], b: list[float]) -> tuple[float, float]:
    """Welch t-statistic and Welch-Satterthwaite p (normal approx tail).

    p via the t CDF approximation is avoided: with n>=100 per side the
    normal approximation to Student-t is accurate to ~1e-3 relative;
    we say so in the receipt rather than pretend exactness.
    """
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    t = (ma - mb) / se if se > 0 else 0.0
    p = math.erfc(abs(t) / math.sqrt(2.0))  # two-sided normal approx
    return t, min(1.0, p)


def onetail_p(z: float) -> float:
    """One-sided upper-tail p for a z-statistic: P(Z > z). Exact via erfc."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# --------------------------------------------------------------- handlers
# (registered lazily by quant_forge.register_handlers() so importing
# this module never mutates the global handler table as a side effect
# of some other import path.)

def _h_quant_shard(ctx) -> tuple[str, dict]:
    spec = ctx.payload.get("spec") or {}
    shard = run_shard(spec)
    (ctx.out / f"shard{spec.get('shard_index', 0)}.json").write_text(
        json.dumps(shard, indent=2))
    return (f"quant shard {spec.get('workload')} idx={spec.get('shard_index')} "
            f"units={spec.get('units')} sha={shard['shard_sha256'][:12]}"), {"shard": True}


def register_handlers() -> None:
    if _FABRIC:
        vc.HANDLERS.setdefault("quant-shard", _h_quant_shard)


register_handlers()
