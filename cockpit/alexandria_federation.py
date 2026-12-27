"""Alexandria federation: remotely-referenced, locally-cached, durably-stored.

Separation of concerns (existing architecture, no new backend):
  - DISCOVERY/METADATA live in the Alexandria SQLite catalog (this phone).
    The phone's disk holds the *index* — thousands of entries cost KBs.
  - PREVIEWS are small files, VSN-cached selectively (.cache, evictable).
  - PAYLOADS reside where they belong: remote source URLs (CC0
    collections), GitHub release assets, or durable VSN roots. The
    phone mints an ``se://`` handle only after *verified materialization*
    (hash checked against the catalog's recorded sha256).

Residency states per entry (`residency` column):
  remote_only   catalogued; bytes live at source_url (never touched phone)
  cached        preview/member pulled into VSN .cache (evictable)
  materialized  full payload verified into a VSN root (se:// handle minted)
  durable       materialized + scrub-anchored (payload hash in catalog)

Worker-direct retrieval: `materialize_for_worker(entry_id, worker_id)`
hands the *remote URL + expected sha256* to a VCN job input instead of
routing bytes through Android — the worker downloads from source,
verifies the hash, and only the *result* crosses back as se://.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import urllib.request
from pathlib import Path

from . import alexandria as ax
from .storage_interface import StorageError

RESIDENCY = ("remote_only", "cached", "materialized", "durable")

_MIGRATION = [
    "ALTER TABLE entries ADD COLUMN residency TEXT DEFAULT 'remote_only'",
    "ALTER TABLE entries ADD COLUMN remote_url TEXT DEFAULT ''",
    "ALTER TABLE entries ADD COLUMN remote_sha256 TEXT DEFAULT ''",
    "ALTER TABLE entries ADD COLUMN remote_size INTEGER DEFAULT 0",
    "ALTER TABLE entries ADD COLUMN preview_ref TEXT DEFAULT ''",
]


def init_federation() -> None:
    ax.init_db()
    conn = ax._connect()
    cols = {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
    for stmt in _MIGRATION:
        col = stmt.split("ADD COLUMN")[1].split()[0]
        if col not in cols:
            conn.execute(stmt)
    conn.commit()
    conn.close()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def register_remote(entry_id: str, *, url: str, sha256: str, size: int = 0,
                    preview_url: str = "") -> dict:
    """Catalogue a remotely-resident asset WITHOUT downloading it."""
    init_federation()
    conn = ax._connect()
    conn.execute(
        "UPDATE entries SET residency='remote_only', remote_url=?, remote_sha256=?, "
        "remote_size=?, preview_ref=?, updated_at=? WHERE id=?",
        (url, sha256, size, preview_url, time.time(), entry_id))
    conn.commit()
    conn.close()
    e = ax.get(entry_id)
    if e is None:
        raise StorageError(f"no catalog entry: {entry_id}")
    return e


def residency_of(entry_id: str) -> str:
    init_federation()
    conn = ax._connect()
    r = conn.execute("SELECT residency, vsn_ref FROM entries WHERE id=?", (entry_id,)).fetchone()
    conn.close()
    if r is None:
        raise StorageError(f"no catalog entry: {entry_id}")
    return r["residency"] or "remote_only"


def materialize(entry_id: str, *, dest_dir: Path | None = None,
                timeout: int = 600) -> Path:
    """Pull a remote payload onto this device *verified*, into the VSN.

    Downloads to a temp file, checks sha256 against the catalog record,
    then publishes through the backend verified pipeline (minting a
    se:// handle). Only then is residency upgraded. Hash mismatch =
    refusal, nothing stored, residency unchanged.
    """
    init_federation()
    e = ax.get(entry_id)
    if e is None:
        raise StorageError(f"no catalog entry: {entry_id}")
    conn = ax._connect()
    meta = conn.execute(
        "SELECT remote_url, remote_sha256, residency FROM entries WHERE id=?",
        (entry_id,)).fetchone()
    conn.close()
    url, want_sha = meta["remote_url"], meta["remote_sha256"]
    if not url:
        raise StorageError(f"{entry_id}: no remote_url recorded (residency={meta['residency']})")
    tmpdir = ax.data_dir() / "alexandria" / "incoming"
    tmpdir.mkdir(parents=True, exist_ok=True)
    tmp = tmpdir / f"{entry_id}.bin"
    req = urllib.request.Request(url, headers={"User-Agent": "SharpEdge-Alexandria/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        # Bounded read: never trust a stream to terminate. Cap at the
        # catalog size (+1 chunk) when known; hard 512MB ceiling else.
        # (QF-IV port fix: an unterminating stream previously looped
        # forever -- caught by the ported hash-guard test.)
        _want = int(meta.get("remote_size") or 0) if hasattr(meta, "get") else 0
        _cap = (_want + (1 << 20)) if _want > 0 else (512 << 20)
        _got = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            _got += len(chunk)
            if _got > _cap:
                out.close()
                tmp.unlink(missing_ok=True)
                raise StorageError(
                    f"{entry_id}: download exceeded expected size "
                    f"({_got} > {_cap}) — refused (unterminating/oversized stream)")
            out.write(chunk)
    got = _sha256_file(tmp)
    if want_sha and got != want_sha:
        tmp.unlink(missing_ok=True)
        raise StorageError(
            f"{entry_id}: sha256 mismatch (catalog {want_sha[:16]}… downloaded {got[:16]}…) — refused")
    # Publish through the verified backend pipeline -> se:// handle.
    from . import virtual_compute as vc
    job_dir = tmpdir / entry_id
    job_dir.mkdir(exist_ok=True)
    staged = job_dir / tmp.name
    shutil_move = tmp.replace(staged)
    handle = vc._publish_result(job_dir, f"alexandria-{entry_id}")
    if not handle:
        raise StorageError(f"{entry_id}: backend publish failed")
    conn = ax._connect()
    conn.execute(
        "UPDATE entries SET residency='materialized', vsn_ref=?, updated_at=? WHERE id=?",
        (handle, time.time(), entry_id))
    conn.commit()
    conn.close()
    return Path(handle)


def materialize_for_worker(entry_id: str, worker_id: str) -> dict:
    """Hand the remote locator to a worker WITHOUT routing bytes via Android.

    Returns a VCN job-input descriptor: the worker downloads url itself,
    verifies sha256, and uses it in place. Android only ever sees the
    resulting se:// handle (if the job publishes).
    """
    init_federation()
    e = ax.get(entry_id)
    if e is None:
        raise StorageError(f"no catalog entry: {entry_id}")
    conn = ax._connect()
    meta = conn.execute(
        "SELECT remote_url, remote_sha256, residency, vsn_ref FROM entries WHERE id=?",
        (entry_id,)).fetchone()
    conn.close()
    if meta["residency"] in ("materialized", "durable") and meta["vsn_ref"]:
        return {"mode": "vsn", "handle": meta["vsn_ref"], "worker_id": worker_id}
    if not meta["remote_url"]:
        raise StorageError(f"{entry_id}: no remote locator and not materialized")
    return {
        "mode": "worker-direct",
        "url": meta["remote_url"],
        "expected_sha256": meta["remote_sha256"],
        "worker_id": worker_id,
        "note": "worker downloads + verifies; bytes never transit Android",
    }


def federation_stats() -> dict:
    init_federation()
    conn = ax._connect()
    rows = conn.execute(
        "SELECT residency, COUNT(*) c, SUM(remote_size) FROM entries GROUP BY residency").fetchall()
    conn.close()
    by_res = {r[0] or "remote_only": {"count": r[1], "remote_bytes": r[2] or 0} for r in rows}
    base = ax.stats()
    return {"total": base["total"], "by_class": base["by_class"],
            "by_residency": by_res,
            "phone_note": "catalog+previews local; payloads remote/cached/materialized per-entry"}
