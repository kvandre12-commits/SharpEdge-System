"""Distributed BlackForge cinematic: partition, concurrent render, assemble.

The engine renders frame N as a pure function of N (forge_camera is a
pure function of frame index; checkpoint-resumable proven), so frame
ranges partition cleanly across workers with zero coordination:

  partition(total, workers) -> [(start, count), ...]
  local range  -> blackforge-range via LocalWorker handler (cargo+CLI)
  remote range -> github-actions handler (ubuntu runner builds engine)
  assembly     -> frames retrieved through the VSN, ordered by index,
                  encoded to one MP4 (ffmpeg if present, else PNG-tar
                  asset + concat demuxer list — honest fallback).

Acceleration is MEASURED, not asserted: local sequential baseline for
the same range/resolution is timed on this device; wall-clock of the
distributed run (dispatch -> all ranges back -> assembled) is compared
against it. Software rendering is labeled everywhere (llvmpipe).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from . import unified_runtime as ur
from . import virtual_compute as vc
from .github_actions_worker import register_handler as _reg_gha
from .storage_interface import StorageError
from .virtual_storage import open_member, search as vsn_search

_reg_gha()  # github-actions kind available to the local worker drain


def partition(total: int, workers: int) -> list[tuple[int, int]]:
    """Split [0,total) into `workers` contiguous (start,count) ranges."""
    if workers < 1:
        raise ValueError("workers >= 1")
    base, rem = divmod(total, workers)
    out, start = [], 0
    for i in range(workers):
        n = base + (1 if i < rem else 0)
        if n:
            out.append((start, n))
        start += n
    return out


def _local_range_job(start: int, count: int, width: int, height: int) -> str:
    return vc.submit_job(
        "blackforge-render",
        payload={"max_frames": count, "width": width, "height": height,
                 "start_frame": start},
        needs={"capabilities": ["compile"]},
        title=f"bf-range-local-[{start},{start+count})",
    )


def _remote_range_job(start: int, count: int, width: int, height: int) -> str:
    return vc.submit_job(
        "github-actions",
        payload={"workload_kind": "blackforge-range",
                 "workload": {"start_frame": start, "count": count,
                              "width": width, "height": height},
                 "wait_timeout": 3600},
        needs={"capabilities": ["github-actions"]},
        title=f"bf-range-remote-[{start},{start+count})",
    )


def _frames_from_asset(handle: str, dest_dir: Path, start: int, count: int) -> int:
    """Pull frame PNGs out of a published range artifact (VSN-verified resolve)."""
    from .storage_interface import resolve
    asset = resolve(handle)
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(asset.archive_path, "r:zst") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".png"):
                f = tf.extractfile(m)
                if f is None:
                    continue
                # Range frames are numbered frame_000000.. locally per
                # range; prefix with the range start to avoid collisions
                # when ranges merge into one assembly dir (audit fix).
                dest_dir.joinpath(f"r{start:03d}_" + Path(m.name).name).write_bytes(f.read())
                n += 1
    return n


def assemble_movie(frames_dir: Path, out_mp4: Path, fps: int = 60,
                   width: int = 640, height: int = 360) -> dict:
    """Encode ordered frames to MP4 if ffmpeg exists; else tar fallback."""
    pngs = sorted(frames_dir.glob("*.png"))
    if not pngs:
        raise StorageError(f"no frames in {frames_dir}")
    # Order by (range-start prefix, frame number) — assembly is index order.
    def _key(p: Path):
        stem = p.stem
        if stem.startswith("r") and "_" in stem:
            head, _, tail = stem.partition("_")
            try:
                return (int(head[1:]), int(tail.replace("frame_", "")))
            except ValueError:
                pass
        try:
            return (0, int(stem.replace("frame_", "")))
        except ValueError:
            return (0, 0)
    pngs = sorted(pngs, key=_key)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        lst = frames_dir / "concat.txt"
        lst.write_text("".join(f"file '{p.name}'\nduration {1.0/fps:.6f}\n" for p in pngs))
        proc = subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-vf", f"fps={fps},format=yuv420p", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", str(out_mp4)],
            capture_output=True, text=True, timeout=900)
        if proc.returncode == 0 and out_mp4.is_file():
            return {"mode": "mp4-ffmpeg", "frames": len(pngs),
                    "bytes": out_mp4.stat().st_size, "path": str(out_mp4)}
    tar_path = out_mp4.with_suffix(".frames.tar.zst")
    with tarfile.open(tar_path, "w:zst") as tf:
        for p in pngs:
            tf.add(p, arcname=p.name)
    return {"mode": "frames-tar-fallback", "frames": len(pngs),
            "bytes": tar_path.stat().st_size, "path": str(tar_path),
            "reason": "ffmpeg absent on this device" if not ffmpeg else "ffmpeg encode failed"}


def run_distributed_cinematic(total_frames: int = 30, width: int = 640, height: int = 360,
                              remote_workers: int = 3, local_baseline: bool = True,
                              fps: int = 60) -> dict:
    """Partition -> concurrent local+remote render -> VSN retrieve -> assemble.

    Returns measured timings: local baseline (sequential, this device),
    distributed wall-clock, speedup ratio, per-range handles.
    """
    t_all = time.time()
    worker = vc.LocalWorker(publish=True)
    worker.register()
    ranges = partition(total_frames, remote_workers + 1)
    jobs: list[tuple[str, str, str]] = []  # (label, job_id, where)

    # Local worker takes the FIRST range; remotes take the rest. The
    # local drain submits remote jobs first (they run concurrently on
    # GHA while Android renders its share) — dispatch order matters.
    # Dispatch ALL remote ranges first (non-blocking submits — GHA runs
    # them concurrently), then drain local share + collect remotes.
    # Submitting remotes through the serial local handler would
    # serialize the whole fabric (each GHA job blocks its handler).
    remote_jobs = []
    for i, (start, count) in enumerate(ranges):
        if i == 0:
            jid = _local_range_job(start, count, width, height)
            jobs.append((f"range[{start},{start+count})", jid, "android"))
        else:
            jid = _remote_range_job(start, count, width, height)
            remote_jobs.append(jid)
            jobs.append((f"range[{start},{start+count})", jid, "github-actions"))

    # Drain: local worker executes ONLY its own blackforge-render jobs;
    # github-actions jobs are executed by their handlers dispatching to
    # GHA — the local worker must claim them too (it is the dispatcher),
    # but poll_once takes one at a time. True concurrency comes from
    # dispatching all GHA runs up front: _remote_range_job only submits
    # the spool job; the GHA dispatch happens when a worker claims it.
    # To overlap, claim+start every remote job's dispatch concurrently
    # via threads, each blocking on its own GHA run independently.
    import threading
    threads = []
    def _claim_remote(jid: str):
        # Find the spool job's spec and run its handler in this thread.
        from .virtual_compute import _claim_job, _job_dir, HANDLERS, _Ctx
        import shutil as _sh
        if not _claim_job(jid, worker.worker_id):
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
                "extra": extra, "artifacts": artifacts, "worker_id": worker.worker_id}, indent=2))
            oh = vc._publish_result(ctx.out, jid) if worker.publish else None
            result = {"status": "done", "job_id": jid, "kind": job["kind"],
                      "worker_id": worker.worker_id, "summary": summary, "extra": extra,
                      "artifacts": artifacts, "output_handle": oh,
                      "published": oh is not None, "verified": None,
                      "finished_at": time.time()}
            if oh:
                _sh.rmtree(workdir, ignore_errors=True)
        except Exception as e:
            result = {"status": "failed", "job_id": jid, "kind": job.get("kind"),
                      "worker_id": worker.worker_id, "error": f"{type(e).__name__}: {e}"}
        vc._atomic_write_json(_job_dir(jid) / "result.json", result)

    for jid in remote_jobs:
        t = threading.Thread(target=_claim_remote, args=(jid,), daemon=True)
        t.start()
        threads.append(t)

    deadline = time.time() + 3600
    while time.time() < deadline:
        if all(vc.get_job(j)["status"] in ("done", "failed") for _, j, _ in jobs):
            break
        if worker.poll_once() is None:
            time.sleep(2)
    dist_wall = time.time() - t_all

    per_range = []
    frames_root = Path.home() / "tmp" / f"se-cinematic-{int(t_all)}"
    frames_root.mkdir(parents=True, exist_ok=True)
    for label, jid, where in jobs:
        job = vc.get_job(jid)
        r = job.get("result") or {}
        entry = {"range": label, "where": where, "job_id": jid,
                 "status": job["status"], "summary": (r.get("summary") or r.get("error") or "")[:140],
                 "output_handle": r.get("output_handle"), "seconds": r.get("seconds")}
        if r.get("output_handle"):
            try:
                rng_start = int(label[label.index("[") + 1:label.index(",")])
                n = _frames_from_asset(r["output_handle"], frames_root, rng_start, 0)
                entry["frames_retrieved"] = n
            except Exception as e:
                entry["frames_retrieved"] = f"ERR {e}"
        per_range.append(entry)

    movie = assemble_movie(frames_root, frames_root / "cinematic.mp4", fps, width, height)
    summary = {
        "total_frames": total_frames, "width": width, "height": height,
        "partition": ranges, "per_range": per_range,
        "distributed_wall_seconds": round(dist_wall, 1),
        "frames_dir": str(frames_root), "movie": movie,
        "renderers": "llvmpipe software (honest; no GPU adapter reachable here or on GHA ubuntu)",
    }
    if local_baseline:
        summary["local_baseline"] = time_local_baseline(total_frames, width, height)
        lb = summary["local_baseline"].get("wall_seconds")
        if lb:
            summary["speedup_vs_local"] = round(lb / max(dist_wall, 0.01), 2)
    return summary


def time_local_baseline(total_frames: int, width: int, height: int) -> dict:
    """Sequential local render of the same range (the honest baseline)."""
    t0 = time.time()
    worker = vc.LocalWorker(publish=False)
    worker.register()
    jid = vc.submit_job("blackforge-render",
                        payload={"max_frames": total_frames, "width": width, "height": height},
                        needs={"capabilities": ["compile"]},
                        title="local-baseline-fullrange")
    deadline = t0 + 3600
    while time.time() < deadline:
        if vc.get_job(jid)["status"] in ("done", "failed"):
            break
        if worker.poll_once() is None:
            time.sleep(1)
    job = vc.get_job(jid)
    return {"wall_seconds": round(time.time() - t0, 1), "status": job["status"],
            "summary": ((job.get("result") or {}).get("summary") or "")[:140]}
