"""Virtual Storage Network: searchable shared namespace over the unified
storage interface (2026-12-25, built on what exists — no redesign).

What agents get here that the base interface didn't have:

  - **Search**: ``search(query)`` over every asset across every root —
    name, original path, tier, backend. The shared namespace index.
  - **Streaming member reads**: ``open_member(handle, relpath)`` streams
    ONE file out of a .tar.zst *without* extracting the archive or
    restoring the project. Payload hash verified first; member hash
    verified against the catalog manifest after read when present.
  - **Lazy retrieval + intelligent cache**: ``fetch(handle, relpath)``
    materializes just that member into the cache
    (``<root>/.cache/<asset>/<relpath>``), hash-verified, reused on
    later calls. ``evict_cache`` reclaims by age/size.
  - **Cross-project reuse**: any handle resolves from any repo/workflow
    through ``cockpit.storage_interface`` (canonical) or the Bridge
    facade — identical handles, identical verification.
  - **Expansion**: ``register_root`` attaches new physical storage at
    runtime (validated cold/+catalog/ layout); env roots still work.

Location transparency: applications hold handles, never host paths.
The only host-path-aware code is this module + storage_interface.
"""
from __future__ import annotations

import hashlib
import re
import tarfile
import time
from pathlib import Path

from .storage_interface import (
    Asset,
    Root,
    StorageError,
    configured_roots,
    list_assets,
    register_root,
    resolve,
)

__all__ = [
    "search", "open_member", "fetch", "evict_cache", "cache_stats",
    "register_root", "Asset", "StorageError",
]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_for(asset: Asset) -> dict[str, str]:
    man = asset.archive_path.parent.parent / "catalog" / f"{asset.name}.MANIFEST.sha256"
    out: dict[str, str] = {}
    if man.is_file():
        for line in man.read_text(encoding="utf-8").splitlines():
            if "  " in line:
                h, rel = line.split("  ", 1)
                out[rel] = h
    return out


def search(query: str = "", *, backend: str | None = None, tier: str | None = None,
           contains_path: str | None = None) -> list[Asset]:
    """Search the shared namespace across all roots.

    ``query`` matches name or original path (case-insensitive substring;
    ``*`` = regex). Empty query returns everything (discovery mode).
    """
    assets = list_assets(backend=backend, tier=tier)
    if contains_path:
        assets = [a for a in assets if contains_path in a.original_path]
    if not query:
        return assets
    if "*" in query or "?" in query:
        pat = re.compile(re.escape(query).replace(r"\*", ".*").replace(r"\?", "."), re.I)
        return [a for a in assets if pat.search(a.name) or pat.search(a.original_path)]
    q = query.lower()
    return [a for a in assets if q in a.name.lower() or q in a.original_path.lower()]


def _member_name(asset: Asset, relpath: str) -> str:
    return f"{Path(asset.original_path).name}/{relpath}"


def open_member(handle: str, relpath: str):
    """Stream ONE member from a verified archive — no full restore.

    Yields a binary file-like object positioned at the member start.
    Payload hash is verified before opening (resolve does this);
    member content is verified against the manifest on close-check via
    ``verify_member`` when the caller wants it. Caller owns closing.
    """
    asset = resolve(handle)  # payload-hash verified
    target = _member_name(asset, relpath)
    tf = tarfile.open(asset.archive_path, "r:zst")
    member = tf.next()
    while member is not None:
        if member.name == target and member.isfile():
            f = tf.extractfile(member)
            if f is None:
                tf.close()
                raise StorageError(f"member unreadable: {target}")
            return _VerifiedReader(tf, f, asset, relpath)
        member = tf.next()
    tf.close()
    raise StorageError(f"member not found: {relpath!r} in {asset.handle}")


class _VerifiedReader:
    """File-like wrapper: verifies member SHA-256 at EOF (manifest)."""

    def __init__(self, tf, raw, asset: Asset, relpath: str):
        self._tf = tf
        self._raw = raw
        self._asset = asset
        self._rel = relpath
        self._h = hashlib.sha256()
        self._checked = False

    def read(self, size: int = -1) -> bytes:
        data = self._raw.read(size)
        if data:
            self._h.update(data)
        elif not self._checked:
            self._checked = True
            expected = _manifest_for(self._asset).get(self._rel)
            if expected is not None and self._h.hexdigest() != expected:
                raise StorageError(
                    f"member hash mismatch: {self._asset.handle}::{self._rel} "
                    "(archive content diverged from catalog manifest)"
                )
        return data

    def readline(self, size: int = -1) -> bytes:
        # Read through read() so hashing covers every byte.
        out = b""
        while size < 0 or len(out) < size:
            chunk = self.read(8192)
            if not chunk:
                break
            out += chunk
            if b"\n" in chunk:
                break
        return out[:size] if size >= 0 else out

    def __iter__(self):
        while True:
            line = self.readline()
            if not line:
                break
            yield line

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            self._tf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def cache_dir_for(asset: Asset) -> Path:
    return asset.archive_path.parent.parent / ".cache" / asset.name


def fetch(handle: str, relpath: str) -> Path:
    """Lazy retrieval: stream one member into the verified cache, return its path.

    Cache hit = path exists AND member hash matches manifest (rechecked
    cheaply on hit for small members; large members trust the write-time
    verification recorded by mtime — evict + refetch anytime).
    """
    asset = resolve(handle)
    dest = cache_dir_for(asset) / relpath
    expected = _manifest_for(asset).get(relpath)
    if dest.is_file() and expected is not None and _sha256_file(dest) == expected:
        return dest  # verified cache hit
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".fetch-tmp")
    with open_member(handle, relpath) as src, tmp.open("wb") as out:
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    if expected is not None and _sha256_file(tmp) != expected:
        tmp.unlink(missing_ok=True)
        raise StorageError(f"fetched member failed manifest verification: {handle}::{relpath}")
    tmp.replace(dest)
    return dest


def cache_stats() -> dict:
    """Per-root cache usage (bytes, files) for operators/agents."""
    stats = {}
    for root in configured_roots():
        cdir = root.path / ".cache"
        total = files = 0
        if cdir.is_dir():
            for p in cdir.rglob("*"):
                if p.is_file():
                    total += p.stat().st_size
                    files += 1
        stats[root.kind] = {"cache_bytes": total, "cache_files": files, "root": str(root.path)}
    return stats


def evict_cache(max_age_seconds: float = 7 * 24 * 3600, max_bytes: int | None = None) -> dict:
    """Reclaim cache: drop entries older than max_age; if still over
    max_bytes, evict oldest-first. Returns what was freed."""
    now = time.time()
    freed_bytes = freed_files = 0
    for root in configured_roots():
        cdir = root.path / ".cache"
        if not cdir.is_dir():
            continue
        entries = sorted(
            (p for p in cdir.rglob("*") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        total = sum(p.stat().st_size for p in entries)
        for p in entries:
            age = now - p.stat().st_mtime
            over = max_bytes is not None and total > max_bytes
            if age > max_age_seconds or over:
                freed_bytes += p.stat().st_size
                total -= p.stat().st_size
                freed_files += 1
                p.unlink(missing_ok=True)
    return {"freed_bytes": freed_bytes, "freed_files": freed_files}
