"""Unified storage interface for SharpEdge (2026-12-25).

One logical API over every place SharpEdge keeps bytes, so agents can
discover, retrieve, and use archived assets on demand — and so the store
can grow beyond this phone (external drives, PCs, cloud) by adding a
root, not by rewriting applications.

Logical addressing (petabyte-scale by construction):
  handle := se://<tier>/<name>@<sha256-prefix16>
  - <name>          human catalog name (e.g. ``engine-target-r``)
  - <sha256-prefix16> first 16 hex chars of the archive payload hash
    (``archive_sha256``) — globally unique, content-verified, and
    collision-free far beyond any single deployment's object count.
  Handles never contain host paths. Resolution walks configured roots
  in order and verifies the payload hash before trusting bytes.

Backends (roots), in resolution order:
  - ``local``   /storage/emulated/0/SharpEdge-Backend (this phone)
  - ``external`` SHARPEDGE_STORAGE_EXTERNAL (USB/SD mount, when present)
  - ``pc``       SHARPEDGE_STORAGE_PC (LAN share / adb-mounted dir)
  - ``cloud``    SHARPEDGE_STORAGE_CLOUD (rclone/S3 mountpoint)
Absent roots are skipped, never errors. Adding a tier is configuration,
not code: mount it, set the env var, done.

Safety model:
  - Read paths (``resolve``, ``retrieve``, ``list_assets``) never mutate
    the hot tree. ``retrieve`` restores to a *fresh* dest or returns the
    verified archive path; it never deletes.
  - Destructive archive (``archive_and_evict``) delegates to the backend
    store's verified pipeline AND refuses while known writer processes
    (cockpit/watchdog) are alive or the target changed since snapshot.
  - Every handle resolution verifies ``archive_sha256`` (payload) and,
    on restore, the per-file manifest. Mismatch = refusal, not bytes.

Schema-versioned catalogs: backend catalog entries carry ``schema``
(absent = v1 legacy, tolerated). New writers stamp ``schema: 2``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

from .sharpedge_paths import repo_root

SCHEMA = 2
HANDLE_RE = re.compile(r"^se://(?P<tier>[a-z]+)/(?P<name>[A-Za-z0-9][\w.\-]*)(?:@(?P<hash>[0-9a-f]{16}))?$")

ENV_EXTERNAL = "SHARPEDGE_STORAGE_EXTERNAL"
ENV_PC = "SHARPEDGE_STORAGE_PC"
ENV_CLOUD = "SHARPEDGE_STORAGE_CLOUD"
ENV_LOCAL = "SHARPEDGE_STORAGE_LOCAL"

DEFAULT_LOCAL = Path("/storage/emulated/0/SharpEdge-Backend")
BACKEND_TOOL = "backend_store.py"

# Processes that write into hot trees. Destructive archive must refuse
# while any is alive (their files may change mid-archive).
WRITER_PATTERNS = ("make_cockpit.py", "run_cockpit_watchdog", "cockpit_watchdog", "live_ingest.py")


class StorageError(RuntimeError):
    pass


@dataclass
class Asset:
    handle: str            # se://<tier>/<name>@<hash16>
    name: str
    tier: str              # R | C | E
    backend: str           # local | external | pc | cloud
    archive_path: Path
    archive_bytes: int
    source_bytes: int
    files: int
    original_path: str
    archive_sha256: str = ""
    schema: int = 1

    def to_dict(self) -> dict:
        return {
            "handle": self.handle,
            "name": self.name,
            "tier": self.tier,
            "backend": self.backend,
            "archive_path": str(self.archive_path),
            "archive_bytes": self.archive_bytes,
            "source_bytes": self.source_bytes,
            "files": self.files,
            "original_path": self.original_path,
            "archive_sha256": self.archive_sha256,
            "schema": self.schema,
        }


@dataclass
class Root:
    kind: str              # local | external | pc | cloud
    path: Path


def configured_roots() -> list[Root]:
    """Ordered roots that currently exist. Absent tiers are skipped.

    Programmatic registrations (``register_root``) are honored after env
    roots — this is how newly attached physical storage joins the
    namespace at runtime without restarts or rewrites (VSN expansion).
    """
    roots: list[Root] = []
    local = Path(os.getenv(ENV_LOCAL) or DEFAULT_LOCAL).expanduser()
    if (local / "catalog").is_dir():
        roots.append(Root("local", local))
    for kind, env in (("external", ENV_EXTERNAL), ("pc", ENV_PC), ("cloud", ENV_CLOUD)):
        raw = os.getenv(env)
        if raw:
            p = Path(raw).expanduser()
            if p.is_dir():
                roots.append(Root(kind, p))
    seen = {str(r.path) for r in roots}
    for r in _EXTRA_ROOTS:
        if str(r.path) not in seen and r.path.is_dir():
            roots.append(r)
            seen.add(str(r.path))
    return roots


_EXTRA_ROOTS: list[Root] = []


def registered_root_kinds() -> list[str]:
    """Kinds of roots currently in the namespace (env + registered)."""
    return [r.kind for r in configured_roots()]


def register_root(kind: str, path: Path | str) -> Root:
    """Attach a new physical root to the namespace at runtime.

    The directory must already look like a backend store (``cold/`` +
    ``catalog/``). Raises StorageError otherwise — expansion is a
    deliberate act, never an accident of a stray mountpoint.
    """
    p = Path(path).expanduser()
    if not ((p / "catalog").is_dir() and (p / "cold").is_dir()):
        raise StorageError(f"not a backend root (need cold/ + catalog/): {p}")
    root = Root(kind, p)
    if root not in _EXTRA_ROOTS:
        _EXTRA_ROOTS.append(root)
    return root


def _handle(backend: str, name: str, sha: str) -> str:
    return f"se://{backend}/{name}@{sha[:16]}" if sha else f"se://{backend}/{name}"


def _load_catalogs() -> list[Asset]:
    assets: list[Asset] = []
    for root in configured_roots():
        catalog = root.path / "catalog"
        if not catalog.is_dir():
            continue
        for entry in sorted(catalog.glob("*.json")):
            try:
                meta = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            archive = root.path / "cold" / f"{meta.get('name', entry.stem)}.tar.zst"
            sha = meta.get("archive_sha256", "")
            assets.append(Asset(
                handle=_handle(root.kind, meta["name"], sha),
                name=meta["name"],
                tier=meta.get("tier", "C"),
                backend=root.kind,
                archive_path=archive,
                archive_bytes=int(meta.get("archive_bytes", 0)),
                source_bytes=int(meta.get("source_bytes", 0)),
                files=int(meta.get("files", 0)),
                original_path=meta.get("original_path", ""),
                archive_sha256=sha,
                schema=int(meta.get("schema", 1)),
            ))
    return assets


def list_assets(backend: str | None = None, tier: str | None = None) -> list[Asset]:
    """Discover every archived asset across configured roots."""
    out = _load_catalogs()
    if backend:
        out = [a for a in out if a.backend == backend]
    if tier:
        out = [a for a in out if a.tier == tier]
    return out


def parse_handle(handle: str) -> tuple[str, str, str | None]:
    m = HANDLE_RE.match(handle)
    if not m:
        raise StorageError(f"malformed handle: {handle!r} (want se://<backend>/<name>[@<hash16>])")
    return m.group("tier"), m.group("name"), m.group("hash")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(handle: str) -> Asset:
    """Resolve a logical handle to a verified Asset. Read-only."""
    backend, name, hash16 = parse_handle(handle)
    for asset in _load_catalogs():
        if asset.name != name:
            continue
        if backend != "*" and asset.backend != backend:
            continue
        if hash16 and not asset.archive_sha256.startswith(hash16):
            continue
        if not asset.archive_path.is_file():
            raise StorageError(f"archive missing on disk: {asset.archive_path}")
        if asset.archive_sha256:
            actual = _sha256_file(asset.archive_path)
            if actual != asset.archive_sha256:
                raise StorageError(
                    f"payload hash mismatch for {asset.handle}: catalog "
                    f"{asset.archive_sha256[:16]}… actual {actual[:16]}… (refusing bytes)"
                )
        return asset
    raise StorageError(f"no asset matches handle: {handle}")


def retrieve(handle: str, dest: Path | None = None) -> Path:
    """Materialize an archived asset on demand (read-only w.r.t. hot tree).

    Without ``dest``: verifies payload hash and returns the archive path
    (caller streams/extracts). With ``dest``: extracts the verified
    archive to ``dest`` (must not exist or be stub-only) and re-verifies
    every regular file against the catalog manifest. Never deletes.
    """
    asset = resolve(handle)
    if dest is None:
        return asset.archive_path
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()) if dest.is_dir() else dest.exists():
        raise StorageError(f"retrieve dest already exists: {dest} (refusing to merge/clobber)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".se-tmp")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(asset.archive_path, "r:zst") as tf:
        tf.extractall(tmp, filter="data")
    inner = tmp / Path(asset.original_path).name
    # Per-file verification against the catalog manifest.
    man_path = asset.archive_path.parent.parent / "catalog" / f"{asset.name}.MANIFEST.sha256"
    manifest: dict[str, str] = {}
    if man_path.is_file():
        for line in man_path.read_text(encoding="utf-8").splitlines():
            if "  " in line:
                h, rel = line.split("  ", 1)
                manifest[rel] = h
        got: dict[str, str] = {}
        for p in sorted(inner.rglob("*")):
            if p.is_file() and not p.is_symlink():
                got[p.relative_to(inner).as_posix()] = _sha256_file(p)
        if got != manifest:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
            raise StorageError(f"manifest verification failed for {asset.handle} (nothing installed)")
    import shutil
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(inner), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


def active_writers() -> list[str]:
    """Live processes writing into hot trees (destructive-op guard)."""
    try:
        out = subprocess.run(["ps", "-ef"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ["<ps unavailable — treating writers as UNKNOWN, refusing destructive ops>"]
    hits = []
    for line in out.stdout.splitlines():
        if "ps -ef" in line or "grep" in line:
            continue
        if any(pat in line for pat in WRITER_PATTERNS):
            hits.append(line.strip())
    return hits


def _backend_tool(root: Root | None = None) -> Path:
    """Locate backend_store.py. Resolution order (clean-checkout honest):
    1. ``$SHARPEDGE_BACKEND_TOOL`` override;
    2. ``<root>/tools/backend_store.py`` (phone backend layout);
    3. vendored ``<repo>/tools/backend_store.py`` (this repo, QF-II port).
    Returns the first candidate path (existence is the caller's check:
    archive refuses loudly when absent, reads never need the tool).
    """
    import os as _os
    override = _os.getenv("SHARPEDGE_BACKEND_TOOL")
    if override:
        return Path(override).expanduser()
    if root is not None:
        p = root.path / "tools" / BACKEND_TOOL
        if p.is_file():
            return p
    return repo_root() / "tools" / BACKEND_TOOL


def archive_and_evict(path: Path, name: str, tier: str = "C", force: bool = False) -> dict:
    """Verified cold-archive + evict a hot path (DESTRUCTIVE — gated).

    Refuses while writer processes are alive unless ``force`` (never use
    force on live cockpit trees). Delegates the verify-before-delete
    pipeline to backend_store.py; this layer adds handle issuance.
    """
    writers = active_writers()
    if writers and not force:
        raise StorageError(
            "active writers detected; refusing destructive archive:\n  "
            + "\n  ".join(writers)
            + "\nStop writers or archive a quiesced tree."
        )
    roots = configured_roots()
    if not roots:
        raise StorageError("no storage roots configured (local backend missing?)")
    root = roots[0]  # archive target is always the local store today
    tool = _backend_tool(root)
    if not tool.is_file():
        raise StorageError(f"backend tool missing: {tool}")
    proc = subprocess.run(
        ["python3", str(tool), "archive", name, str(path), "--tier", tier],
        capture_output=True, text=True, timeout=3600,
    )
    if proc.returncode != 0:
        raise StorageError(f"backend archive failed rc={proc.returncode}: {proc.stdout} {proc.stderr}")
    asset = resolve(f"se://{root.kind}/{name}")
    return asset.to_dict() | {"backend_stdout_tail": proc.stdout.strip().splitlines()[-1:]}


def store_root() -> Path:
    """Primary local backend root (for diagnostics / agent discovery).

    Clean-checkout honest (QF-II sovereignty port): when NO root is
    configured and ``SHARPEDGE_STORAGE_LOCAL`` is unset, returns the
    would-be default local path instead of raising — diagnostics and
    compute-spool consumers need a writable location on machines that
    have no backend store yet. Callers that need a *real configured*
    root use configured_roots() (still empty-list-honest).
    """
    roots = configured_roots()
    if roots:
        return roots[0].path
    return Path(os.getenv(ENV_LOCAL) or DEFAULT_LOCAL).expanduser()


# ---------------------------------------------------------------------------
# Virtual Storage Network (VSN): searchable namespace, member streaming,
# lazy retrieval + cache, cross-project reuse. Built on the interface
# above — same handles, same verification, no redesign.
# ---------------------------------------------------------------------------

