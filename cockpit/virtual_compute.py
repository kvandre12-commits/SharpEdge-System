"""SharpEdge Virtual Compute Network (VCN) — unified execution fabric.

Extends the agent coalition + Virtual Storage Network: workers on
Android/Linux/Windows/servers register CPU/GPU/RAM/storage capabilities
in a shared spool; agents discover compute, submit jobs, and exchange
assets through ``se://`` handles in both directions — inputs are
fetched lazily from archives, results are published back as new
``se://`` assets. Applications hold handles and job ids, never worker
hostnames or paths (location transparency, same rule as storage).

Fabric layout (one spool root, works on shared FS / LAN share / cloud
mount / Syncthing — no server process required)::

    $SHARPEDGE_COMPUTE_ROOT (default <backend>/compute)
        workers/<worker_id>.json     capability + heartbeat records
        jobs/<job_id>/job.json       immutable spec
        jobs/<job_id>/claim.json     O_EXCL claim by a worker
        jobs/<job_id>/result.json    terminal result (+ output handle)
        jobs/<job_id>/work/out/      handler artifacts (published, evicted)

Job kinds (priority workloads): ``render`` (CPU/GPU), ``compile``
(rustc/cargo), ``math-verify`` (deterministic checks incl. member-hash
verification), ``research`` (parallel snippet fan-out), ``python``
(generic). Workers advertise only capabilities they truly have —
a CPU-only worker never claims gpu-render work.

Destructive archive of *results* uses the backend store's verified
pipeline on the worker-owned workdir only (quiesced by construction);
hot trees are never touched by workers. This module never archives
live repos/DBs/outputs.

Honest scope: single spool directory (no broker daemon needed), FIFO
by submission order with capability matching, no preemption. Scales
by adding workers/roots, not by redesigning.
"""
from __future__ import annotations

import ast
import binascii
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .storage_interface import DEFAULT_LOCAL, StorageError, configured_roots  # noqa: F401  (store_root no longer needed here)

__all__ = [
    "probe_capabilities", "register_worker", "heartbeat", "list_workers",
    "discover", "submit_job", "get_job", "list_jobs", "LocalWorker",
    "compute_root", "StorageError",
]


# ---------------------------------------------------------------- spool

def compute_root() -> Path:
    """Spool location. Resolution (QF-II clean-checkout honest):
    1. $SHARPEDGE_COMPUTE_ROOT;
    2. <configured storage root>/compute (phone backend);
    3. $HOME/.sharpedge/compute (foreign hosts: CI, laptops — the
       Android default /storage path does not exist there and mkdir
       parents would fail loudly; proven by CI run 52041681676).
    """
    raw = os.getenv("SHARPEDGE_COMPUTE_ROOT")
    if raw:
        return Path(raw).expanduser()
    roots = configured_roots()
    if roots:
        return roots[0].path / "compute"
    return Path.home() / ".sharpedge" / "compute"


def _workers_dir() -> Path:
    d = compute_root() / "workers"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _jobs_dir() -> Path:
    d = compute_root() / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> float:
    return time.time()


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- probing

def _meminfo() -> tuple[int, int]:
    total = free = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
    except OSError:
        pass
    if not total:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            free = total
        except (ValueError, OSError):
            pass
    return total, free


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware", "cpu implementer")):
                return line.split(":", 1)[-1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _probe_gpu() -> list[dict]:
    gpus: list[dict] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                if line.strip():
                    gpus.append({"name": line.strip(), "available": True, "vendor": "nvidia"})
        except (OSError, subprocess.SubprocessError):
            pass
    if Path("/dev/kgsl-3d0").exists():
        # Honest: Adreno silicon present, vendor HAL blocked from Termux.
        gpus.append({
            "name": "Adreno (Qualcomm, /dev/kgsl-3d0)", "available": False,
            "vendor": "qualcomm",
            "note": "vendor Vulkan HAL unreachable from Termux namespace; CPU rendering only",
        })
    vulkaninfo = shutil.which("vulkaninfo")
    if vulkaninfo and not gpus:
        try:
            out = subprocess.run([vulkaninfo, "--summary"], capture_output=True, text=True, timeout=10).stdout
            for m in re.finditer(r"deviceName\s*=\s*(.+)", out):
                gpus.append({"name": m.group(1).strip(), "available": True, "vendor": "vulkan"})
                break
        except (OSError, subprocess.SubprocessError):
            pass
    return gpus


def _probe_storage() -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    candidates = [r.path for r in configured_roots()] + [compute_root(), Path.home()]
    for p in candidates:
        if str(p) in seen or not p.exists():
            continue
        seen.add(str(p))
        try:
            du = shutil.disk_usage(p)
        except OSError:
            continue
        out.append({"path": str(p), "total_bytes": du.total, "free_bytes": du.free})
    return out


def default_worker_id() -> str:
    host = socket.gethostname() or "host"
    slug = re.sub(r"[^A-Za-z0-9\-]+", "-", host).strip("-") or "host"
    return f"{platform.system().lower()}-{platform.machine()}-{slug}"


def probe_capabilities(worker_id: str | None = None) -> dict:
    wid = worker_id or default_worker_id()
    total_ram, free_ram = _meminfo()
    gpus = _probe_gpu()
    caps = ["python", "math-verify", "research", "render"]
    if shutil.which("rustc") or shutil.which("cargo") or shutil.which("gcc"):
        caps.append("compile")
    if any(g.get("available") for g in gpus):
        caps.append("gpu-render")
    if shutil.which("gh"):
        caps.append("github-actions")  # provider reachable via gh CLI
    try:
        load1 = os.getloadavg()[0]
    except (AttributeError, OSError):
        load1 = 0.0
    return {
        "worker_id": wid,
        "entrypoint": "local",
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "cpu_model": _cpu_model(),
        "load1": round(load1, 3),
        "ram_total_bytes": total_ram,
        "ram_free_bytes": free_ram,
        "gpu": gpus,
        "storage": _probe_storage(),
        "capabilities": caps,
        "tools": {t: shutil.which(t) for t in ("rustc", "cargo", "gcc", "nvidia-smi", "vulkaninfo")},
        "registered_at": _now(),
        "heartbeat_at": _now(),
        "status": "online",
        "schema": 1,
    }


# ---------------------------------------------------------------- registry

def register_worker(desc: dict) -> dict:
    desc = dict(desc)
    desc["heartbeat_at"] = _now()
    desc.setdefault("registered_at", desc["heartbeat_at"])
    _atomic_write_json(_workers_dir() / f"{desc['worker_id']}.json", desc)
    return desc


def heartbeat(worker_id: str, **updates) -> dict | None:
    path = _workers_dir() / f"{worker_id}.json"
    if not path.is_file():
        return None
    try:
        desc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    desc.update(updates)
    _, free_ram = _meminfo()
    desc["ram_free_bytes"] = free_ram
    try:
        desc["load1"] = round(os.getloadavg()[0], 3)
    except (AttributeError, OSError):
        pass
    desc["heartbeat_at"] = _now()
    _atomic_write_json(path, desc)
    return desc


def _running_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for claim in _jobs_dir().glob("*/claim.json"):
        try:
            w = json.loads(claim.read_text(encoding="utf-8")).get("worker_id")
            r = claim.parent / "result.json"
            if w and not r.exists():
                counts[w] = counts.get(w, 0) + 1
        except (OSError, ValueError):
            continue
    return counts


def list_workers(fresh_seconds: float = 300.0, include_stale: bool = False) -> list[dict]:
    out: list[dict] = []
    running = _running_counts()
    for entry in sorted(_workers_dir().glob("*.json")):
        try:
            d = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d["running_jobs"] = running.get(d.get("worker_id", ""), 0)
        d["fresh"] = (_now() - float(d.get("heartbeat_at", 0))) < fresh_seconds
        if d["fresh"] or include_stale:
            out.append(d)
    return out


def discover(capability: str | None = None, *, gpu: bool = False,
             min_ram_bytes: int = 0, fresh_seconds: float = 300.0) -> list[dict]:
    """Discover workers able to run a workload, least-loaded first."""
    out = []
    for w in list_workers(fresh_seconds=fresh_seconds):
        if capability and capability not in w.get("capabilities", []):
            continue
        if gpu and not any(g.get("available") for g in w.get("gpu", [])):
            continue
        if int(w.get("ram_free_bytes", 0)) < min_ram_bytes:
            continue
        out.append(w)
    out.sort(key=lambda w: (w.get("running_jobs", 0), -int(w.get("ram_free_bytes", 0))))
    return out


# ---------------------------------------------------------------- jobs

def submit_job(kind: str, payload: dict | None = None, inputs: list[dict] | None = None,
               needs: dict | None = None, title: str = "") -> str:
    job_id = f"{kind}-{uuid.uuid4().hex[:8]}"
    spec = {
        "job_id": job_id, "kind": kind, "title": title or kind,
        "payload": payload or {}, "inputs": inputs or [],
        "needs": needs or {}, "created_at": _now(), "schema": 1,
    }
    _atomic_write_json(_jobs_dir() / job_id / "job.json", spec)
    return job_id


def _job_dir(job_id: str) -> Path:
    return _jobs_dir() / job_id


def get_job(job_id: str) -> dict:
    d = _job_dir(job_id)
    spec_path = d / "job.json"
    if not spec_path.is_file():
        raise StorageError(f"no such job: {job_id}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    result_path = d / "result.json"
    claim_path = d / "claim.json"
    if result_path.is_file():
        spec["status"] = json.loads(result_path.read_text(encoding="utf-8")).get("status", "done")
        spec["result"] = json.loads(result_path.read_text(encoding="utf-8"))
    elif claim_path.is_file():
        spec["status"] = "running"
        spec["claim"] = json.loads(claim_path.read_text(encoding="utf-8"))
    else:
        spec["status"] = "pending"
    return spec


def list_jobs(status: str | None = None) -> list[dict]:
    out = []
    for job_file in sorted(_jobs_dir().glob("*/job.json")):
        try:
            job = get_job(job_file.parent.name)
        except (StorageError, OSError, ValueError):
            continue
        if status is None or job["status"] == status:
            out.append(job)
    return out


def _claim_job(job_id: str, worker_id: str) -> bool:
    claim = _job_dir(job_id) / "claim.json"
    claim.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"worker_id": worker_id, "claimed_at": _now()}))
    return True


def _pending_jobs() -> list[dict]:
    out = []
    for job_file in _jobs_dir().glob("*/job.json"):
        d = job_file.parent
        if (d / "claim.json").exists() or (d / "result.json").exists():
            continue
        try:
            out.append(json.loads(job_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda j: j.get("created_at", 0))
    return out


# ---------------------------------------------------------------- handlers

def _run(argv: list[str], cwd: Path, timeout: float, env_extra: dict | None = None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        p = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True,
                           timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return -9, (e.stdout or "") if isinstance(e.stdout, str) else "", f"TIMEOUT after {timeout}s"


class _Ctx:
    def __init__(self, job: dict, workdir: Path):
        self.job = job
        self.payload = job.get("payload") or {}
        self.workdir = workdir
        self.out = workdir / "out"
        self.out.mkdir(parents=True, exist_ok=True)
        self.inputs: list[dict] = []

    def fetch_inputs(self) -> list[dict]:
        from .storage_interface import retrieve as se_retrieve
        from .virtual_storage import fetch as vsn_fetch

        manifest = []
        for i, inp in enumerate(self.job.get("inputs") or []):
            handle = inp["handle"]
            if inp.get("member"):
                path = vsn_fetch(handle, inp["member"])
                manifest.append({"handle": handle, "member": inp["member"], "path": str(path)})
            else:
                dest = self.workdir / "assets" / f"{i}-{Path(inp.get('name', 'asset'))}"
                path = se_retrieve(handle, dest)
                manifest.append({"handle": handle, "path": str(path)})
        (self.workdir / "inputs.json").write_text(json.dumps(manifest, indent=2))
        self.inputs = manifest
        return manifest


def _h_python(ctx: _Ctx):
    code = ctx.payload.get("code", "")
    if not code:
        raise ValueError("python job needs payload.code")
    script = ctx.workdir / "job.py"
    script.write_text(code)
    rc, so, se = _run([sys.executable, str(script)], ctx.workdir,
                      float(ctx.payload.get("timeout", 120)),
                      {"SE_VCN_INPUTS": str(ctx.workdir / "inputs.json")})
    (ctx.out / "stdout.txt").write_text(so)
    return f"rc={rc} out={so.strip().splitlines()[-1:] }", {"returncode": rc, "stderr_tail": se[-500:]}


_MATH_NS = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_MATH_NS.update({"abs": abs, "min": min, "max": max, "round": round})
_MATH_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd,
               ast.Call, ast.keyword)


def _eval_expr(expr: str):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _MATH_NODES):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _MATH_NS:
            raise ValueError(f"unknown name: {node.id}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _MATH_NS):
            raise ValueError("only whitelisted math functions may be called")
    return eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, dict(_MATH_NS))


def _h_math_verify(ctx: _Ctx):
    from .virtual_storage import open_member

    results = []
    for chk in ctx.payload.get("checks") or []:
        ctype = chk.get("type")
        if ctype == "eval":
            value = _eval_expr(chk["expr"])
            expected = float(chk["expected"])
            ok = abs(float(value) - expected) <= float(chk.get("tol", 1e-9))
            results.append({**chk, "value": value, "ok": ok})
        elif ctype == "member_sha256":
            h = hashlib.sha256()
            with open_member(chk["handle"], chk["member"]) as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
            ok = h.hexdigest() == chk["expected_sha256"]
            results.append({**chk, "actual_sha256": h.hexdigest(), "ok": ok})
        else:
            results.append({**chk, "ok": False, "error": f"unknown check type {ctype!r}"})
    passed = sum(1 for r in results if r["ok"])
    verdict = passed == len(results) and bool(results)
    (ctx.out / "verify.json").write_text(json.dumps(
        {"checks": results, "passed": passed, "total": len(results), "verdict": verdict}, indent=2))
    return f"{passed}/{len(results)} checks passed verdict={verdict}", {"verdict": verdict}


def _h_compile(ctx: _Ctx):
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("compile job but no rustc on this worker (honest incapability)")
    if ctx.payload.get("source_member"):
        from .virtual_storage import open_member
        sm = ctx.payload["source_member"]
        with open_member(sm["handle"], sm["member"]) as f:
            code = f.read().decode()
    else:
        code = ctx.payload.get("code", "fn main(){println!(\"hello\");}")
    src = ctx.workdir / "main.rs"
    src.write_text(code)
    # NOTE: the spool lives on shared storage (noexec), so build+run must
    # happen in exec-capable private space; only artifacts cross back.
    # _run executes `prog` from `builddir` — keep both in $HOME/tmp.
    import tempfile
    builddir = Path(tempfile.mkdtemp(prefix="vcn-build-", dir=Path.home() / "tmp"))
    prog = builddir / "prog"
    rc, so, se = _run([rustc, "-O", str(src), "-o", str(prog)], ctx.workdir, 300)
    if rc != 0:
        raise RuntimeError(f"rustc failed rc={rc}: {se[-800:]}")
    extra = {"prog_sha256": _sha256_file(prog), "prog_bytes": prog.stat().st_size}
    summary = f"compiled prog {extra['prog_bytes']}B sha256={extra['prog_sha256'][:16]}"
    try:
        if ctx.payload.get("run"):
            rc2, so2, _ = _run([str(prog)], ctx.workdir, 60)
            extra["program_stdout"] = so2.strip()
            summary += f" run_rc={rc2} out={so2.strip()[:80]!r}"
        # Publish provenance (source + hash), not the binary: spool FS is
        # noexec and binaries are platform-specific anyway. Desktop
        # workers may copy prog into out/ if their payload asks.
        if ctx.payload.get("publish_binary"):
            shutil.copy2(prog, ctx.out / "prog")
        (ctx.out / "main.rs").write_text(code)
    finally:
        shutil.rmtree(builddir, ignore_errors=True)
    return summary, extra


def _png_bytes(w: int, h: int, rows: list[bytes]) -> bytes:
    raw = b"".join(b"\x00" + r for r in rows)

    def chunk(t: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", binascii.crc32(t + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _h_render(ctx: _Ctx):
    w = min(int(ctx.payload.get("width", 160)), 512)
    h = min(int(ctx.payload.get("height", 120)), 512)
    seed = int(ctx.payload.get("seed", 0))
    scene = ctx.payload.get("scene", "gradient")
    rows: list[bytes] = []
    if scene == "mandel":
        max_iter = 80
        x0, x1, y0, y1 = -2.2, 1.0, -1.2, 1.2
        for py in range(h):
            row = bytearray()
            cy = y0 + (y1 - y0) * py / max(h - 1, 1)
            for px in range(w):
                cx = x0 + (x1 - x0) * px / max(w - 1, 1)
                zx = zy = 0.0
                it = 0
                while zx * zx + zy * zy <= 4.0 and it < max_iter:
                    zx, zy = zx * zx - zy * zy + cx, 2 * zx * zy + cy
                    it += 1
                v = it * 255 // max_iter
                row += bytes(((v + seed) % 256, (v * 2 + seed) % 256, (255 - v + seed) % 256))
            rows.append(bytes(row))
    elif scene == "plasma":
        for py in range(h):
            row = bytearray()
            for px in range(w):
                v = math.sin(px / 19.0 + seed) + math.cos(py / 23.0) + math.sin((px + py) / 31.0)
                t = int((v + 3) / 6 * 255)
                row += bytes((t, (t * 2 + seed) % 256, 255 - t))
            rows.append(bytes(row))
    else:  # gradient
        for py in range(h):
            row = bytearray()
            for px in range(w):
                row += bytes(((px * 255 // max(w - 1, 1) + seed) % 256,
                              (py * 255 // max(h - 1, 1)) % 256,
                              ((px + py) * 255 // max(w + h - 2, 1) + seed) % 256))
            rows.append(bytes(row))
    png = _png_bytes(w, h, rows)
    (ctx.out / "render.png").write_bytes(png)
    meta = {"renderer": "cpu-stdlib", "gpu_used": False, "scene": scene,
            "width": w, "height": h, "seed": seed, "png_bytes": len(png),
            "png_sha256": hashlib.sha256(png).hexdigest()}
    (ctx.out / "render.json").write_text(json.dumps(meta, indent=2))
    return f"rendered {scene} {w}x{h} seed={seed} png={len(png)}B (CPU)", meta


def _h_research(ctx: _Ctx):
    tasks = ctx.payload.get("tasks") or []
    tdir = ctx.workdir / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)

    def run_one(task, idx):
        script = tdir / f"task_{idx}.py"
        script.write_text(task.get("code", ""))
        rc, so, se = _run([sys.executable, str(script)], ctx.workdir,
                          float(task.get("timeout", 120)))
        return {"id": task.get("id", str(idx)), "returncode": rc,
                "stdout_tail": so.strip()[-500:], "stderr_tail": se[-300:]}

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as ex:
        results = list(ex.map(run_one, tasks, range(len(tasks))))
    (ctx.out / "research.json").write_text(json.dumps({"tasks": results}, indent=2))
    ok = sum(1 for r in results if r["returncode"] == 0)
    return f"{ok}/{len(tasks)} research tasks ok (parallel)", {"tasks_ok": ok}


HANDLERS = {
    "python": _h_python,
    "math-verify": _h_math_verify,
    "compile": _h_compile,
    "render": _h_render,
    "research": _h_research,
}


def _publish_result(outdir: Path, job_id: str) -> str | None:
    """Publish handler artifacts as a new se:// asset via backend_store.

    Tool resolution (QF-II port): root-local tool wins, else the
    repo-vendored tools/backend_store.py via storage_interface.
    """
    from .storage_interface import _backend_tool, configured_roots as _roots

    roots = _roots()
    if not roots:
        return None
    root = roots[0]
    tool = _backend_tool(root)
    if not tool.is_file():
        return None
    name = f"job-{job_id}-result"
    proc = subprocess.run(
        [sys.executable, str(tool), "archive", name, str(outdir), "--tier", "C"],
        capture_output=True, text=True, timeout=900,
    )
    if proc.returncode != 0:
        return None
    meta_path = root.path / "catalog" / f"{name}.json"
    sha = ""
    if meta_path.is_file():
        sha = json.loads(meta_path.read_text(encoding="utf-8")).get("archive_sha256", "")
    return f"se://{root.kind}/{name}@{sha[:16]}" if sha else f"se://{root.kind}/{name}"


# ---------------------------------------------------------------- worker

class LocalWorker:
    """Working local VCN worker: registers capabilities, claims matching
    jobs from the spool, executes handlers, publishes results as se://."""

    def __init__(self, worker_id: str | None = None, publish: bool = True):
        self.worker_id = worker_id or default_worker_id()
        self.publish = publish
        self.desc = probe_capabilities(self.worker_id)

    def register(self) -> dict:
        return register_worker(self.desc)

    def heartbeat(self) -> None:
        heartbeat(self.worker_id)

    def _capable(self, job: dict) -> bool:
        needs = job.get("needs") or {}
        caps = self.desc.get("capabilities", [])
        for c in needs.get("capabilities", []):
            if c not in caps:
                return False
        if needs.get("gpu") and not any(g.get("available") for g in self.desc.get("gpu", [])):
            return False
        if int(needs.get("min_ram_bytes", 0)) > int(self.desc.get("ram_free_bytes", 0)):
            return False
        return job.get("kind") in HANDLERS

    def poll_once(self) -> str | None:
        """Claim+execute at most one matching pending job. Returns job_id."""
        self.heartbeat()
        for job in _pending_jobs():
            if not self._capable(job):
                continue
            if not _claim_job(job["job_id"], self.worker_id):
                continue
            self._execute(job)
            return job["job_id"]
        return None

    def run_loop(self, max_seconds: float = 120.0, interval: float = 2.0) -> int:
        self.register()
        deadline = _now() + max_seconds
        processed = 0
        while _now() < deadline:
            if self.poll_once() is not None:
                processed += 1
            else:
                time.sleep(interval)
        self.heartbeat()
        return processed

    def _execute(self, job: dict) -> None:
        job_id = job["job_id"]
        jdir = _job_dir(job_id)
        workdir = jdir / "work"
        started = _now()
        try:
            if workdir.exists():
                shutil.rmtree(workdir)
            workdir.mkdir(parents=True)
            ctx = _Ctx(job, workdir)
            if job.get("inputs"):
                ctx.fetch_inputs()
            handler = HANDLERS[job["kind"]]
            summary, extra = handler(ctx)
            artifacts = sorted(p.name for p in ctx.out.iterdir() if p.is_file())
            (ctx.out / "results.json").write_text(json.dumps({
                "job_id": job_id, "kind": job["kind"], "title": job.get("title"),
                "summary": summary, "extra": extra, "artifacts": artifacts,
                "worker_id": self.worker_id,
            }, indent=2))
            if "results.json" not in artifacts:
                artifacts.append("results.json")
            output_handle = _publish_result(ctx.out, job_id) if self.publish else None
            result = {
                "status": "done", "job_id": job_id, "kind": job["kind"],
                "worker_id": self.worker_id, "summary": summary, "extra": extra,
                "artifacts": artifacts, "output_handle": output_handle,
                "published": output_handle is not None,
                "workdir": str(workdir) if not output_handle else None,
                "finished_at": _now(), "seconds": round(_now() - started, 2),
            }
            # Completion != verification: verdict-bearing kinds carry an
            # explicit verified flag; never read "done" as "proven".
            if job["kind"] in ("math-verify", "lean-verify"):
                result["verified"] = bool(extra.get("verdict"))
            else:
                result["verified"] = None  # execution-only kind
            if output_handle:
                shutil.rmtree(workdir, ignore_errors=True)
        except Exception as e:  # worker must survive bad jobs; record, move on
            result = {
                "status": "failed", "job_id": job_id, "kind": job.get("kind"),
                "worker_id": self.worker_id, "error": f"{type(e).__name__}: {e}",
                "finished_at": _now(), "seconds": round(_now() - started, 2),
            }
        _atomic_write_json(jdir / "result.json", result)
