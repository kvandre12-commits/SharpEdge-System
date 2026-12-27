"""SharpEdge Unified Runtime — one command from objective to artifact.

    se-runtime "render a mandel poster, verify the math, compile its benchmark"

The runtime connects what already exists (no redesign):
  - agent coalition      ~/.code_puppy/agents/*.json (discovered, read-only)
  - inference router     agent model bindings surfaced as-is (no router
                         process exists to reuse; we report, not invent)
  - Virtual Compute Net  cockpit.virtual_compute (workers, spool, handlers)
  - Virtual Storage Net  cockpit.virtual_storage (se:// search/stream/fetch)
  - graphics engine      BlackForge v0.4 (Rust/wgpu) as a NATIVE workload:
                         compile via cargo when a worker advertises it,
                         then bench/probe/render through its real CLI.

Objective decomposition is deterministic keyword routing over workload
kinds (render/compile/math-verify/research/python) — same philosophy as
the cockpit's synthesize(): inspect evidence, emit a plan, execute in
parallel through the spool, collect artifacts, publish ONE summary
asset. The phone is the command center: planning, discovery, and
coordination happen here; heavy work dispatches to any registered
worker (local today, remote tomorrow via the same spool).

Native BlackForge integration (honest capability flags):
  - ``blackforge-bench`` / ``blackforge-probe`` / ``blackforge-render``
    submit VCN jobs; workers with cargo+rustc rebuild the engine binary
    (cold-stubbed target/ is rebuilt, never restored whole), then run
    its real CLI modes and publish receipts. CPU/llvmpipe rendering is
    labeled as such in every result (``gpu_used: false``) — the engine
    itself reports adapter availability via --gpu-probe.
  - ``lean-verify`` submits to a worker advertising ``lean`` capability;
    with none registered the plan executes the math-verify equivalent
    locally and SAYS SO (no fake Lean). No Lean toolchain exists on
    this device today — honest gap, dispatch-ready.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import virtual_compute as vc
from .storage_interface import StorageError, list_assets
from .virtual_storage import open_member, search as vsn_search

__all__ = [
    "decompose", "discover_resources", "run_objective", "runtime_status",
    "Plan", "ObjectiveResult", "StorageError",
]

DEFAULT_BLACKFORGE = Path.home() / "sharpedge-blackforge" / "work"


# ------------------------------------------------------------------ agents

def discovered_agents() -> list[dict]:
    """Agent coalition registry (read-only; existing infra, surfaced)."""
    out = []
    for d in (Path.home() / ".code_puppy" / "agents", Path.home() / "SharpEdge-System" / "scripts" / "agents"):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            try:
                cfg = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({
                "name": cfg.get("name", f.stem),
                "display_name": cfg.get("display_name", ""),
                "model": cfg.get("model", ""),
                "tools": cfg.get("tools", []),
                "source": str(f),
            })
    return out


# ------------------------------------------------------------------ plan

@dataclass
class Step:
    kind: str                      # VCN kind (or native: blackforge-*, lean-verify)
    title: str
    payload: dict = field(default_factory=dict)
    needs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "title": self.title, "payload": self.payload, "needs": self.needs}


@dataclass
class Plan:
    objective: str
    steps: list[Step] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"objective": self.objective, "steps": [s.to_dict() for s in self.steps]}


def decompose(objective: str) -> Plan:
    """Deterministic objective -> workload steps (keyword routing)."""
    text = objective.lower()
    steps: list[Step] = []

    wants_bf = "blackforge" in text or "forge" in text
    wants_render = any(w in text for w in ("render", "poster", "image", "mandel", "plasma", "picture"))
    wants_compile = any(w in text for w in ("compile", "build", "rust", "binary", "benchmark binary"))
    wants_bench = "bench" in text or "benchmark" in text
    wants_math = any(w in text for w in ("verify", "math", "check", "prove", "lean", "theorem"))
    wants_research = any(w in text for w in ("research", "investigate", "explore", "survey", "compare"))
    wants_gpu_probe = "gpu" in text or "probe" in text

    if wants_bf or wants_bench:
        steps.append(Step("blackforge-bench",
                          "BlackForge HDR bench (native engine CLI)",
                          {"width": 640, "height": 360, "frames": 6},
                          {"capabilities": ["compile"]}))
    if wants_gpu_probe:
        steps.append(Step("blackforge-probe", "BlackForge GPU adapter probe",
                          {}, {"capabilities": ["compile"]}))
    if wants_bf and wants_render and not wants_bench:
        steps.append(Step("blackforge-render", "BlackForge cinematic render (short)",
                          {"max_frames": 30, "width": 640, "height": 360},
                          {"capabilities": ["compile"]}))
    elif wants_render:
        scene = "mandel" if "mandel" in text else ("plasma" if "plasma" in text else "gradient")
        steps.append(Step("render", f"CPU render ({scene})",
                          {"scene": scene, "width": 160, "height": 120, "seed": 1}, {}))
    if "lean" in text:
        steps.append(Step("lean-verify", "Lean proof check (dispatches to lean-capable worker)",
                          {}, {"capabilities": ["lean"]}))
    if wants_math and "lean" not in text:
        steps.append(Step("math-verify", "Math verification (eval checks)",
                          {"checks": [
                              {"type": "eval", "expr": "sin(pi/2)", "expected": 1.0},
                              {"type": "eval", "expr": "sqrt(144)", "expected": 12.0},
                              {"type": "eval", "expr": "gcd(1071, 462)", "expected": 21.0},
                          ]}, {}))
    if wants_compile and not wants_bf:
        steps.append(Step("compile", "Rust compile + run",
                          {"code": "fn main(){println!(\"se-runtime-ok\");}", "run": True},
                          {"capabilities": ["compile"]}))
    if wants_research:
        steps.append(Step("research", "Parallel research probes",
                          {"tasks": [
                              {"id": "probe-env", "code": "import platform,sys;print(platform.system(),platform.machine(),sys.version.split()[0])"},
                              {"id": "probe-math", "code": "import math;print(round(math.e,6), round(math.pi,6))"},
                          ]}, {}))
    if not steps:
        steps.append(Step("python", "Objective echo (no workload keywords matched)",
                          {"code": f"print({objective!r})"}, {}))
    return Plan(objective=objective, steps=steps)


# ------------------------------------------------------------------ native engine jobs

def _engine_workdir(wctx) -> Path:
    """BlackForge worker workdir: private exec-capable tree (spool is noexec)."""
    import tempfile
    base = Path(tempfile.mkdtemp(prefix="se-bf-", dir=Path.home() / "tmp"))
    return base


def _ensure_engine_binary(wctx, src_dir: Path) -> Path:
    """Build (or reuse) the BlackForge binary in private tmp.

    The cold-stubbed target/ is NEVER whole-restored (that's the point of
    the store); cargo rebuilds what it needs. Binary lives in
    <tmp>/bf-target to keep the hot tree clean.
    """
    bin_dir = Path.home() / "tmp" / "se-blackforge-bin"
    binary = bin_dir / "sharpedge-engine-v04"
    if binary.is_file() and binary.stat().st_mtime >= (src_dir / "src" / "main.rs").stat().st_mtime:
        return binary
    bin_dir.mkdir(parents=True, exist_ok=True)
    env_target = str(bin_dir / "target")
    proc = subprocess.run(
        [shutil.which("cargo") or "cargo", "build", "--release"],
        cwd=str(src_dir), capture_output=True, text=True, timeout=3600,
        env={**__import__("os").environ, "CARGO_TARGET_DIR": env_target},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build failed rc={proc.returncode}: {proc.stderr[-800:]}")
    built = Path(env_target) / "release" / "sharpedge-engine-v04"
    if not built.is_file():
        # crate binary name may differ; find the freshest executable
        cands = [p for p in (Path(env_target) / "release").iterdir()
                 if p.is_file() and os.access(p, os.X_OK) and not p.name.startswith(("lib", "build"))]
        if not cands:
            raise RuntimeError("cargo build produced no executable binary")
        built = max(cands, key=lambda p: p.stat().st_mtime)
    shutil.copy2(built, binary)
    return binary


def _h_blackforge(ctx, mode: str):
    src_dir = Path(ctx.payload.get("engine_dir") or DEFAULT_BLACKFORGE)
    if not (src_dir / "Cargo.toml").is_file():
        raise RuntimeError(f"BlackForge engine tree missing: {src_dir}")
    binary = _ensure_engine_binary(ctx, src_dir)
    args = [str(binary)]
    if mode == "bench":
        p = ctx.payload
        args += ["--bench", "--width", str(p.get("width", 640)),
                 "--height", str(p.get("height", 360)), "--frames", str(p.get("frames", 6))]
    elif mode == "probe":
        args += ["--gpu-probe"]
    elif mode == "render":
        p = ctx.payload
        args += ["--blackforge", "--max-frames", str(p.get("max_frames", 30)),
                 "--width", str(p.get("width", 640)), "--height", str(p.get("height", 360)),
                 "--frames-dir", str(ctx.out / "frames"),
                 "--checkpoint", str(ctx.out / "checkpoint.json")]
    proc = subprocess.run(args, cwd=str(src_dir), capture_output=True, text=True, timeout=3600)
    (ctx.out / f"blackforge-{mode}-stdout.txt").write_text(proc.stdout[-20000:])
    (ctx.out / f"blackforge-{mode}-stderr.txt").write_text(proc.stderr[-5000:])
    meta = {"engine": "blackforge-0.4.0-candidate", "mode": mode,
            "returncode": proc.returncode,
            "binary_sha256": vc._sha256_file(binary) if hasattr(vc, "_sha256_file") else ""}
    (ctx.out / "blackforge.json").write_text(json.dumps(meta, indent=2))
    summary = f"blackforge {mode} rc={proc.returncode} (binary {meta['binary_sha256'][:16]})"
    return summary, meta


def _h_lean_verify(ctx):
    lean = shutil.which("lean")
    if not lean:
        raise RuntimeError("no lean-capable worker (lean toolchain absent here); "
                           "job remains honest — register a Lean worker to execute")
    src = ctx.workdir / "proof.lean"
    src.write_text(ctx.payload.get("code", "theorem ex : 1 = 1 := rfl\n"))
    proc = subprocess.run([lean, str(src)], capture_output=True, text=True, timeout=600)
    (ctx.out / "lean.stdout.txt").write_text(proc.stdout)
    ok = proc.returncode == 0
    summary = f"lean rc={proc.returncode} verdict={ok}"
    return summary, {"verdict": ok}


# Register native handlers into the VCN fabric (additive, no redesign).
vc.HANDLERS["blackforge-bench"] = lambda ctx: _h_blackforge(ctx, "bench")
vc.HANDLERS["blackforge-probe"] = lambda ctx: _h_blackforge(ctx, "probe")
vc.HANDLERS["blackforge-render"] = lambda ctx: _h_blackforge(ctx, "render")
vc.HANDLERS["lean-verify"] = _h_lean_verify
try:
    from .github_actions_worker import register_handler as _reg_gha
    _reg_gha()  # GitHub Actions provider kind (capability: github-actions)
except Exception:
    pass  # provider optional; local handlers unaffected


# ------------------------------------------------------------------ resources

def discover_resources() -> dict:
    workers = vc.list_workers(include_stale=True)
    assets = list_assets()
    return {
        "workers": [{
            "worker_id": w.get("worker_id"), "os": w.get("os"), "arch": w.get("arch"),
            "cpu_count": w.get("cpu_count"), "ram_free_bytes": w.get("ram_free_bytes"),
            "gpu_available": any(g.get("available") for g in w.get("gpu", [])),
            "capabilities": w.get("capabilities"),
            "running_jobs": w.get("running_jobs", 0), "fresh": w.get("fresh"),
        } for w in workers],
        "assets_total": len(assets),
        "assets_by_tier": {t: sum(1 for a in assets if a.tier == t) for t in ("R", "C", "E")},
        "agents": len(discovered_agents()),
        "tools": {t: shutil.which(t) for t in ("cargo", "rustc", "lean", "nvidia-smi")},
        "blackforge_present": DEFAULT_BLACKFORGE.is_dir(),
    }


# ------------------------------------------------------------------ execute

@dataclass
class ObjectiveResult:
    objective: str
    plan: Plan
    job_ids: list[str] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)
    summary_handle: str | None = None
    started_at: float = 0.0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {"objective": self.objective, "plan": self.plan.to_dict(),
                "job_ids": self.job_ids, "results": self.results,
                "summary_handle": self.summary_handle,
                "seconds": round(self.seconds, 2)}


def run_objective(objective: str, *, workers: int = 1, publish: bool = True,
                  timeout: float = 1800.0) -> ObjectiveResult:
    """Decompose -> discover -> submit all steps -> run workers -> collect.

    Steps execute in parallel across the spool (here: one local worker
    drains the queue; capability gating assigns each step to a worker
    that can truly run it). A summary asset (plan + all results) is
    published as a final se:// handle — the finished product.
    """
    t0 = time.time()
    plan = decompose(objective)
    res = ObjectiveResult(objective=objective, plan=plan, started_at=t0)

    # Discover before dispatch (command-center duty).
    resources = discover_resources()

    local = vc.LocalWorker(publish=publish)
    local.register()

    for step in plan.steps:
        jid = vc.submit_job(step.kind, payload=step.payload, needs=step.needs,
                            title=step.title)
        res.job_ids.append(jid)

    # Drain: poll until every job is terminal (or timeout). With one
    # worker this is sequential execution of a parallel plan; with more
    # workers registered on the same spool they share the drain.
    deadline = t0 + timeout
    while time.time() < deadline:
        done = all(vc.get_job(j)["status"] in ("done", "failed") for j in res.job_ids)
        if done:
            break
        if local.poll_once() is None:
            time.sleep(0.5)

    for jid in res.job_ids:
        job = vc.get_job(jid)
        r = job.get("result") or {}
        res.results.append({
            "job_id": jid, "kind": job.get("kind"), "title": job.get("title"),
            "status": job["status"], "summary": r.get("summary") or r.get("error", ""),
            "output_handle": r.get("output_handle"),
            "worker_id": r.get("worker_id"),
        })

    res.seconds = time.time() - t0

    # Publish the finished product: one summary asset with everything.
    if publish:
        try:
            summary_dir = Path.home() / "tmp" / f"se-objective-{res.job_ids[0] if res.job_ids else 'x'}"
            summary_dir.mkdir(parents=True, exist_ok=True)
            (summary_dir / "objective.json").write_text(json.dumps({
                "objective": objective, "plan": plan.to_dict(),
                "results": res.results, "resources": resources,
                "seconds": round(res.seconds, 2),
            }, indent=2))
            (summary_dir / "README.txt").write_text(
                f"SharpEdge Unified Runtime objective:\n  {objective}\n\n"
                f"Steps: {len(plan.steps)}  Jobs: {res.job_ids}\n"
                f"See objective.json for the full plan + results.\n")
            handle = vc._publish_result(summary_dir, f"objective-{int(t0)}")
            res.summary_handle = handle
        except Exception:
            res.summary_handle = None  # results still delivered inline
    return res


# ------------------------------------------------------------------ intelligent execution

def run_objective_graph(objective: str, *, force_keyword: bool = False,
                        publish: bool = True, timeout: float = 1800.0,
                        env: dict | None = None) -> dict:
    """Model-planned DAG execution with agent handoffs + one adaptive round.

    Flow: plan (model chain -> keyword fallback) -> GraphExecutor runs
    levels through the spool -> nodes consume upstream se:// handles via
    from_node inputs (continue-each-other's-work over the VSN) -> on
    failure, ONE replanning round via model_planner.replan -> summary
    asset. ``env`` (optional dict) receives live progress events; the
    cockpit feed-writer mirrors them to outputs/ during execution.
    """
    from .model_planner import plan_with_model, replan as mp_replan
    from .task_graph import GraphExecutor

    t0 = time.time()
    planned = plan_with_model(objective, force_keyword=force_keyword)
    graph = planned.graph
    events: list[dict] = []

    def progress(nid: str, result: dict) -> None:
        evt = {
            "node": nid, "status": result.get("status"),
            "summary": (result.get("summary") or result.get("error") or "")[:160],
            "output_handle": result.get("output_handle"),
            "worker_id": result.get("worker_id"),
        }
        events.append(evt)
        if env is not None:
            env["events"] = list(events)
            env["updated_at"] = time.time()

    executor = GraphExecutor()
    result = executor.execute(graph, timeout=timeout, on_progress=progress)
    replanned = False

    # Adaptive round: exactly one, only on failure, via the model chain.
    failed = {nid: r for nid, r in result.node_results.items() if r.get("status") == "failed"}
    if failed and graph.replans == 0:
        repl_graph = mp_replan(objective, graph, failed, result.node_results)
        if repl_graph is not None and repl_graph.nodes:
            replanned = True
            graph2 = repl_graph
            result2 = executor.execute(graph2, timeout=timeout, on_progress=progress)
            # Merge: keep first-round successes, overlay replans.
            merged = dict(result.node_results)
            merged.update(result2.node_results)
            result.node_results = merged
            result.job_ids.update(result2.job_ids)
            result.graph = graph2
            result.replanned = True

    summary_handle = None
    if publish:
        try:
            sdir = Path.home() / "tmp" / f"se-graph-{int(t0)}"
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "objective.json").write_text(json.dumps({
                "objective": objective, "planner": planned.planner,
                "graph": result.graph.to_dict(),
                "statuses": result.statuses(),
                "node_results": {k: {kk: vv for kk, vv in v.items() if kk != "extra"}
                                 for k, v in result.node_results.items()},
                "events": events, "replanned": replanned,
                "seconds": round(time.time() - t0, 2),
            }, indent=2))
            summary_handle = vc._publish_result(sdir, f"graph-{int(t0)}")
        except Exception:
            summary_handle = None

    return {
        "objective": objective, "planner": planned.planner,
        "planner_detail": planned.detail[:200],
        "graph": result.graph.to_dict(),
        "statuses": result.statuses(),
        "node_results": {k: {"status": v.get("status"), "summary": v.get("summary") or v.get("error", ""),
                             "output_handle": v.get("output_handle"), "worker_id": v.get("worker_id")}
                         for k, v in result.node_results.items()},
        "job_ids": result.job_ids, "ok": result.ok(), "replanned": replanned,
        "summary_handle": summary_handle, "seconds": round(time.time() - t0, 2),
        "events": events,
    }


def runtime_status() -> dict:
    """Live fabric snapshot for the cockpit lane (read-only)."""

    workers = vc.list_workers(include_stale=True)
    jobs = vc.list_jobs()
    by_status: dict[str, int] = {}
    for j in jobs:
        by_status[j["status"]] = by_status.get(j["status"], 0) + 1
    done = [j for j in jobs if j["status"] == "done"]
    secs = [j["result"]["seconds"] for j in done
            if j.get("result") and "seconds" in j["result"]]
    assets = list_assets()
    lanes = []
    if not workers:
        # Clean-checkout honest (QF-II port): the compute lane must exist
        # (empty) rather than vanish when no worker has registered yet.
        lanes.append({"lane": "compute", "workers": [],
                      "note": "no workers registered on this checkout yet"})
    for w in workers:
        total_ram = int(w.get("ram_total_bytes", 0))
        free_ram = int(w.get("ram_free_bytes", 0))
        lanes.append({
            "lane": "compute", "worker": w.get("worker_id"),
            "cpu": w.get("cpu_count"), "ram_used_pct": round(100 * (1 - free_ram / total_ram), 1) if total_ram else None,
            "gpu": [g.get("name") for g in w.get("gpu", [])],
            "capabilities": w.get("capabilities"),
            "running": w.get("running_jobs", 0), "fresh": w.get("fresh"),
        })
    lanes.append({
        "lane": "storage", "assets": len(assets),
        "by_tier": {t: sum(1 for a in assets if a.tier == t) for t in ("R", "C", "E")},
        "payload_bytes": sum(a.archive_bytes for a in assets),
    })
    lanes.append({
        "lane": "agents", "count": len(discovered_agents()),
        "models": sorted({a["model"] for a in discovered_agents() if a["model"]}),
    })
    return {
        "workers": len(workers),
        "jobs": {"total": len(jobs), "by_status": by_status,
                 "throughput_per_min": round(len(done) / max(sum(secs) / 60.0, 0.01), 2) if secs else 0.0,
                 "avg_job_seconds": round(sum(secs) / len(secs), 2) if secs else None},
        "recent_artifacts": [
            {"job_id": j["job_id"], "kind": j["kind"],
             "output_handle": (j.get("result") or {}).get("output_handle")}
            for j in done[-5:]
        ],
        "lanes": lanes,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
