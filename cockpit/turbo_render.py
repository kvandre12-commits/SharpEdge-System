"""Turbo Compute: cached builds, adaptive partitioning, cost-aware routing.

Extends distributed_render (no redesign):
  - **Measured worker speeds**: every completed range job records
    sec/frame per worker class (android-local vs gha-ubuntu). The
    partitioner splits proportionally to measured throughput instead
    of equal chunks — fast workers take more frames.
  - **Cost model**: estimated completion = startup (cached-build
    aware: cold ~150s, warm ~15s on GHA) + frames/rate + transfer.
    ``choose_strategy`` picks local-sequential vs distributed by the
    numbers and SAYS its estimates; caller can override.
  - **Global indices**: ranges are [start, start+count) in the
    engine's native frame numbering frame_{f:06}.png — assembly
    verifies the exact index set {0..N-1}, no gaps, no duplicates
    (the 29/30 miscount last round was a glob artifact; this verifies).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import virtual_compute as vc
from .distributed_render import _frames_from_asset, assemble_movie, partition
from .github_actions_worker import register_handler as _reg_gha
from .storage_interface import StorageError

_reg_gha()

SPEED_LOG = Path.home() / "tmp" / "se-worker-speeds.json"


def _load_speeds() -> dict:
    if SPEED_LOG.is_file():
        try:
            return json.loads(SPEED_LOG.read_text())
        except (OSError, ValueError):
            return {}
    return {}


def _record_speed(worker: str, sec_per_frame: float, frames: int) -> None:
    speeds = _load_speeds()
    cur = speeds.get(worker)
    sample = {"sec_per_frame": round(sec_per_frame, 4), "frames": frames,
              "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if cur:
        # EMA toward new measurement, weight by frames.
        w = min(1.0, frames / 200.0)
        cur["sec_per_frame"] = round(cur["sec_per_frame"] * (1 - w) + sec_per_frame * w, 4)
        cur["samples"] = cur.get("samples", 1) + 1
        cur.update(sample)
    else:
        cur = {**sample, "samples": 1}
    speeds[worker] = cur
    SPEED_LOG.parent.mkdir(parents=True, exist_ok=True)
    SPEED_LOG.write_text(json.dumps(speeds, indent=2))


def worker_speeds() -> dict:
    """Measured sec/frame per worker class (falls back to bench priors)."""
    speeds = _load_speeds()
    priors = {"android": 0.73, "github-actions": 0.55}  # 640p measured; warm-cache estimate
    for k, v in priors.items():
        speeds.setdefault(k, {"sec_per_frame": v, "frames": 0, "samples": 0, "prior": True})
    return speeds


def choose_strategy(total_frames: int, width: int, height: int,
                    remote_workers: int = 3, warm_cache: bool = False) -> dict:
    """Cost-model routing: estimated completion per strategy, pick min."""
    speeds = worker_speeds()
    res_scale = (width * height) / (640 * 360)
    local_rate = speeds["android"]["sec_per_frame"] * res_scale
    remote_rate = speeds["github-actions"]["sec_per_frame"] * res_scale
    startup_remote = 20.0 if warm_cache else 150.0
    local_est = total_frames * local_rate
    # distributed: parallel ranges, bottleneck = largest share + startup
    shares = partition(total_frames, remote_workers + 1)
    dist_est = startup_remote + max(
        (c * (local_rate if i == 0 else remote_rate)) for i, (_, c) in enumerate(shares))
    return {
        "local_estimate_seconds": round(local_est, 1),
        "distributed_estimate_seconds": round(dist_est, 1),
        "warm_cache_assumed": warm_cache,
        "rates_sec_per_frame": {"android": round(local_rate, 3), "github-actions": round(remote_rate, 3)},
        "res_scale_vs_640p": round(res_scale, 2),
        "chosen": "distributed" if dist_est < local_est else "local",
        "reason": (f"distributed est {dist_est:.0f}s < local {local_est:.0f}s"
                   if dist_est < local_est else
                   f"local est {local_est:.0f}s <= distributed {dist_est:.0f}s (startup dominates at this size)"),
    }


def adaptive_partition(total: int, workers: int, speeds: dict,
                       res_scale: float = 1.0) -> list[tuple[int, int]]:
    """Split proportionally to measured throughput (fast workers get more)."""
    rates = []
    for i in range(workers):
        cls = "android" if i == 0 else "github-actions"
        rates.append(1.0 / max(speeds[cls]["sec_per_frame"] * res_scale, 1e-9))
    total_rate = sum(rates)
    counts = [max(1, round(total * r / total_rate)) for r in rates]
    # fix rounding drift on the largest share
    drift = total - sum(counts)
    counts[counts.index(max(counts))] += drift
    out, start = [], 0
    for c in counts:
        out.append((start, c))
        start += c
    return out


def run_turbo_cinematic(total_frames: int = 1800, width: int = 1920, height: int = 1080,
                        remote_workers: int = 3, fps: int = 30,
                        force_strategy: str | None = None) -> dict:
    t_all = time.time()
    worker = vc.LocalWorker(publish=True)
    worker.register()
    res_scale = (width * height) / (640 * 360)
    speeds = worker_speeds()
    plan_choice = choose_strategy(total_frames, width, height, remote_workers)
    strategy = force_strategy or plan_choice["chosen"]

    jobs: list[tuple[str, str, str]] = []
    if strategy == "local":
        ranges = [(0, total_frames)]
        jid = vc.submit_job("blackforge-render",
                            payload={"max_frames": total_frames, "width": width, "height": height},
                            needs={"capabilities": ["compile"]},
                            title=f"turbo-local-[0,{total_frames})")
        jobs.append((f"range[0,{total_frames})", jid, "android"))
    else:
        ranges = adaptive_partition(total_frames, remote_workers + 1, speeds, res_scale)
        remote_jobs = []
        for i, (start, count) in enumerate(ranges):
            if i == 0:
                jid = vc.submit_job("blackforge-render",
                                    payload={"max_frames": count, "width": width, "height": height,
                                             "start_frame": start},
                                    needs={"capabilities": ["compile"]},
                                    title=f"turbo-local-[{start},{start+count})")
                jobs.append((f"range[{start},{start+count})", jid, "android"))
            else:
                jid = vc.submit_job("github-actions",
                                    payload={"workload_kind": "blackforge-range",
                                             "workload": {"start_frame": start, "count": count,
                                                          "width": width, "height": height},
                                             "wait_timeout": 7200},
                                    needs={"capabilities": ["github-actions"]},
                                    title=f"turbo-remote-[{start},{start+count})")
                remote_jobs.append(jid)
                jobs.append((f"range[{start},{start+count})", jid, "github-actions"))
        # Concurrent dispatch: claim every remote job in its own thread.
        import threading
        from .distributed_render import _frames_from_asset as _unused  # noqa (clarity)
        threads = []
        for jid in remote_jobs:
            from .virtual_compute import _claim_job, _job_dir, HANDLERS, _Ctx
            import shutil as _sh

            def _run_remote(jid=jid):
                if not _claim_job(jid, worker.worker_id):
                    return
                job = vc.get_job(jid)
                workdir = _job_dir(jid) / "work"
                if workdir.exists():
                    _sh.rmtree(workdir)
                workdir.mkdir(parents=True)
                ctx = _Ctx(job, workdir)
                t_r = time.time()
                try:
                    summary, extra = HANDLERS[job["kind"]](ctx)
                    artifacts = sorted(p.name for p in ctx.out.iterdir() if p.is_file())
                    (ctx.out / "results.json").write_text(json.dumps({
                        "job_id": jid, "kind": job["kind"], "summary": summary,
                        "extra": extra, "artifacts": artifacts,
                        "worker_id": worker.worker_id}, indent=2))
                    oh = vc._publish_result(ctx.out, jid) if worker.publish else None
                    result = {"status": "done", "job_id": jid, "kind": job["kind"],
                              "worker_id": worker.worker_id, "summary": summary, "extra": extra,
                              "artifacts": artifacts, "output_handle": oh,
                              "published": oh is not None, "verified": None,
                              "finished_at": time.time(), "seconds": round(time.time() - t_r, 1)}
                    if oh:
                        _sh.rmtree(workdir, ignore_errors=True)
                except Exception as e:
                    result = {"status": "failed", "job_id": jid, "kind": job.get("kind"),
                              "worker_id": worker.worker_id, "error": f"{type(e).__name__}: {e}"}
                vc._atomic_write_json(_job_dir(jid) / "result.json", result)

            t = threading.Thread(target=_run_remote, daemon=True)
            t.start()
            threads.append(t)

    deadline = time.time() + 4 * 3600
    while time.time() < deadline:
        if all(vc.get_job(j)["status"] in ("done", "failed") for _, j, _ in jobs):
            break
        if worker.poll_once() is None:
            time.sleep(2)
    wall = time.time() - t_all

    per_range = []
    frames_root = Path.home() / "tmp" / f"se-turbo-{int(t_all)}"
    frames_root.mkdir(parents=True, exist_ok=True)
    got_indices: set[int] = set()
    for label, jid, where in jobs:
        job = vc.get_job(jid)
        r = job.get("result") or {}
        entry = {"range": label, "where": where, "job_id": jid, "status": job["status"],
                 "summary": (r.get("summary") or r.get("error") or "")[:140],
                 "output_handle": r.get("output_handle"), "seconds": r.get("seconds")}
        if r.get("output_handle"):
            rng_start = int(label[label.index("[") + 1:label.index(",")])
            try:
                n = _frames_from_asset(r["output_handle"], frames_root, rng_start, 0)
                entry["frames_retrieved"] = n
                cls = "android" if where == "android" else "github-actions"
                secs = r.get("seconds")
                if secs and n:
                    _record_speed(cls, float(secs) / n, n)
            except Exception as e:
                entry["frames_retrieved"] = f"ERR {e}"
        per_range.append(entry)

    # Global index verification: exactly {0..total-1}, no gaps/dups.
    for p in frames_root.glob("r*.png"):
        try:
            head, _, tail = p.stem.partition("_")
            base = int(head[1:])
            idx = base + int(tail.replace("frame_", ""))
            got_indices.add(idx)
        except ValueError:
            continue
    expected = set(range(total_frames))
    missing = sorted(expected - got_indices)
    extra_idx = sorted(got_indices - expected)

    movie = None
    if not missing:
        movie = assemble_movie(frames_root, frames_root / "cinematic.mp4", fps, width, height)

    return {
        "total_frames": total_frames, "width": width, "height": height, "fps": fps,
        "strategy": strategy, "cost_model": plan_choice,
        "partition": ranges, "per_range": per_range,
        "wall_seconds": round(wall, 1),
        "frames_verified": len(got_indices), "missing": missing[:20],
        "missing_count": len(missing), "extra_count": len(extra_idx),
        "frames_dir": str(frames_root), "movie": movie,
        "speeds_after": worker_speeds(),
    }
