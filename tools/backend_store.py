#!/usr/bin/env python3
"""SharpEdge Backend Store — verified cold-archive for dev artifacts.

Usage:
  backend_store.py archive <name> <path> [--tier R|C] [--keep]
  backend_store.py restore <name> [--dest DIR]
  backend_store.py list
  backend_store.py status

Safety contract:
  archive = manifest(SHA-256 per regular file) -> tar.zst -> extract to
            verify dir -> re-hash every regular file -> source signature
            re-checked (size drift) -> catalog (atomic) -> signature
            re-checked again -> ONLY THEN delete source + leave stub.
  Restore enforces the archive payload SHA-256 when the catalog carries
  one (`scrub` anchors older entries), then re-verifies the manifest.
  Any failure before the delete step leaves the source byte-identical.

Scope limits (blind audit 2026-12-25, honest):
  - Verification covers REGULAR FILE CONTENTS only. Symlinks round-trip
    via tar but are not hashed; empty dirs/modes ride along in tar.
    Do not archive trees whose correctness depends on link targets.
  - Same-size content mutation by a concurrent writer between snapshot
    and delete can evade the size-based drift gates; quiesce writers
    (e.g. pause builds) before archiving live trees.
  - This is a same-device archive manager, NOT distributed storage and
    NOT an independent backup: payloads share the phone's one disk.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BACKEND = Path(
    os.getenv("SHARPEDGE_BACKEND_ROOT")
    or os.getenv("SHARPEDGE_STORAGE_LOCAL")
    or "/storage/emulated/0/SharpEdge-Backend"
)
HOME = Path.home()
COLDPATH = BACKEND / "cold"
CATALOG = BACKEND / "catalog"
STUBS = BACKEND / "stubs"
COLDSEARCH = COLDPATH  # fallback root for `list`/status discovery

STUB_NAME = ".COLDSTORE"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path) -> dict[str, str]:
    """{relative_posix_path: sha256} for every regular file under root."""
    man: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        man[rel] = sha256_file(p)
    return man


def verify_tree(root: Path, manifest: dict[str, str]) -> tuple[bool, str]:
    got = build_manifest(root)
    if got == manifest:
        return True, f"{len(manifest)} files identical"
    missing = set(manifest) - set(got)
    extra = set(got) - set(manifest)
    changed = [k for k in manifest if k in got and got[k] != manifest[k]]
    bits = []
    if missing:
        bits.append(f"missing={sorted(missing)[:3]}")
    if extra:
        bits.append(f"extra={sorted(extra)[:3]}")
    if changed:
        bits.append(f"changed={changed[:3]}")
    return False, "; ".join(bits) or "mismatch"


def write_stub(hot_path: Path, name: str, archive: str, nbytes: int, nfiles: int) -> None:
    """Stub lives INSIDE the recreated dir (or beside a file). Audit 2026-12-25:
    the v1 version wrote to hot_path.parent — the recreated dir's parent —
    so stubs sat one level up, invisible at the archived path itself."""
    if hot_path.is_dir():
        stub = hot_path / STUB_NAME
    else:
        stub = hot_path.with_suffix(hot_path.suffix + ".COLDSTORE")
        stub.parent.mkdir(parents=True, exist_ok=True)
    body = (
        f"COLD-STORED by SharpEdge Backend Store\n"
        f"name: {name}\narchive: {archive}\n"
        f"original: {hot_path}\nbytes: {nbytes} files: {nfiles}\n"
        f"restore: backend_store.py restore {name}\n"
        f"catalog: {CATALOG}/{name}.json\n"
    )
    stub.write_text(body, encoding="utf-8")


def _fsync_tree_dirs(p: Path) -> None:
    """Best-effort fsync of a path and its parent (durability before delete)."""
    for q in (p, p.parent):
        try:
            fd = os.open(q, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


def _atomic_write(path: Path, data: bytes) -> None:
    """Write via tmp+rename+fsync: readers never see a torn file (audit M1)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    _fsync_tree_dirs(path)


def _tree_signature(root: Path) -> dict[str, int]:
    """{rel: size} for regular files — cheap change detector (audit C2)."""
    sig: dict[str, int] = {}
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                sig[p.relative_to(root).as_posix()] = p.stat().st_size
            except OSError:
                pass
    return sig


def _acquire_name_lock(name: str):
    """Per-name exclusive lock via O_EXCL create (audit C1).

    flock() returns ENOSYS on this kernel (FUSE/seccomp), so atomic file
    creation is the portable primitive: the lock file's existence IS the
    lock. Returns the path on success, None if held. Stale locks (crashed
    holder) are detected by age in the caller message; remove manually
    only after confirming no holder is alive."""
    lock_path = BACKEND / f".lock-{name}"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return None
    os.write(fd, f"pid={os.getpid()}\n".encode())
    os.close(fd)
    return lock_path


def _release_name_lock(name: str) -> None:
    (BACKEND / f".lock-{name}").unlink(missing_ok=True)


def cmd_archive(args) -> int:
    src = Path(args.path).resolve()
    name = args.name
    tier = args.tier
    # Audit 2026-12-25: name is interpolated into paths; reject traversal.
    if not name or "/" in name or ".." in name or name.startswith("."):
        print(f"FAIL: invalid archive name: {name!r}")
        return 2
    if not src.exists():
        print(f"FAIL: source does not exist: {src}")
        return 2
    if src.name == STUB_NAME or src.suffix == ".COLDSTORE":
        print("FAIL: refusing to archive a stub")
        return 2
    lock_path = _acquire_name_lock(name)
    if lock_path is None:
        print(f"FAIL: another archive/restore holds '{name}' (lock file). Refusing to race.")
        holder = (BACKEND / f".lock-{name}").read_text(encoding="utf-8", errors="replace").strip()
        print(f"       lock: {BACKEND / f'.lock-{name}'} [{holder}]")
        print("       If that pid is dead, remove the lock file consciously and retry.")
        return 5
    try:
        return _archive_locked(args, src, name, tier)
    finally:
        _release_name_lock(name)


def _archive_locked(args, src: Path, name: str, tier: str) -> int:
    dest = COLDPATH / f"{name}.tar.zst"
    meta_path = CATALOG / f"{name}.json"
    if dest.exists() or meta_path.exists():
        print(f"FAIL: archive '{name}' already exists (refusing to overwrite)")
        return 2

    is_dir = src.is_dir()
    print(f"[1/5] manifesting {src} ...")
    t0 = time.time()
    manifest = build_manifest(src) if is_dir else {src.name: sha256_file(src)}
    total = sum(src.stat().st_size for _ in manifest) if not is_dir else None
    if is_dir:
        total = sum(p.stat().st_size for p in src.rglob("*") if p.is_file() and not p.is_symlink())
    nfiles = len(manifest)
    print(f"      {nfiles} files, {total} bytes ({time.time()-t0:.1f}s)")

    print(f"[2/5] archiving -> {dest} ...")
    sig_before = _tree_signature(src) if is_dir else {src.name: src.stat().st_size}
    with tarfile.open(dest, "w:zst") as tf:
        tf.add(src, arcname=src.name)
    # fsync the archive file itself before it can ever justify a delete (audit M1)
    with open(dest, "rb") as _f:
        os.fsync(_f.fileno())
    asize = dest.stat().st_size
    print(f"      archive {asize} bytes ({100*asize/max(total,1):.1f}% of source)")

    print("[3/5] extracting to verify dir ...")
    verify_dir = BACKEND / f".verify-{name}"
    if verify_dir.exists():
        shutil.rmtree(verify_dir)
    verify_dir.mkdir(parents=True)
    with tarfile.open(dest, "r:zst") as tf:
        tf.extractall(verify_dir, filter="data")
    restored_root = verify_dir / src.name

    print("[4/5] re-hashing restored tree ...")
    # Audit H3 fix (archive side): files verify as files, trees as trees.
    if is_dir:
        ok, msg = verify_tree(restored_root, manifest)
    else:
        exp = manifest.get(src.name)
        ok = restored_root.is_file() and exp is not None and sha256_file(restored_root) == exp
        msg = "1 file identical" if ok else "single-file hash mismatch"
    if not ok:
        print(f"FAIL: verification failed ({msg}). Source UNTOUCHED. Aborting.")
        shutil.rmtree(verify_dir, ignore_errors=True)
        dest.unlink(missing_ok=True)
        return 3
    print(f"      OK: {msg}")
    shutil.rmtree(verify_dir, ignore_errors=True)

    # Audit C2 fix: the verified snapshot must still be the live tree.
    # Re-signature BEFORE cataloging; any drift = abort with source intact.
    sig_after = _tree_signature(src) if is_dir else {src.name: src.stat().st_size}
    if sig_after != sig_before:
        print("FAIL: source changed during archive (post-verify drift). Source UNTOUCHED.")
        dest.unlink(missing_ok=True)
        return 3
    print("      source unchanged since snapshot: OK")

    meta = {
        "name": name,
        "tier": tier,
        "original_path": str(src),
        "is_dir": is_dir,
        "archive": str(dest),
        "archive_bytes": asize,
        "source_bytes": total,
        "files": nfiles,
        "manifest_sha256_of_manifest": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        "archive_sha256": sha256_file(dest),  # audit: catalog now anchors the payload itself
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "restore_cmd": f"backend_store.py restore {name}",
    }
    _atomic_write(meta_path, (json.dumps(meta, indent=2) + "\n").encode())
    _atomic_write(
        CATALOG / f"{name}.MANIFEST.sha256",
        "".join(f"{v}  {k}\n" for k, v in sorted(manifest.items())).encode(),
    )
    print(f"[5/5] catalog written: {meta_path}")

    if args.keep:
        print("      --keep: source left in place (dry archive only).")
        return 0

    print("      deleting verified source + writing stub ...")
    # Final drift gate immediately before deletion (audit C2, second check).
    if not args.keep:
        sig_final = _tree_signature(src) if is_dir else {src.name: src.stat().st_size}
        if sig_final != sig_before:
            print("FAIL: source changed after catalog write. Aborting before delete;")
            print("       archive+catalog kept (--keep semantics); fix the writer and re-run.")
            return 3
    if is_dir:
        shutil.rmtree(src)
        src.mkdir(parents=True, exist_ok=True)
    else:
        src.unlink()
    write_stub(src, name, str(dest), total, nfiles)
    print(f"OK: '{name}' cold-stored. Freed ~{total - asize} bytes (net of archive).")
    return 0


def cmd_restore(args) -> int:
    # Audit L3: validate name like archive does (no traversal into catalog).
    if not args.name or "/" in args.name or ".." in args.name or args.name.startswith("."):
        print(f"FAIL: invalid archive name: {args.name!r}")
        return 2
    lock_path = _acquire_name_lock(args.name)
    if lock_path is None:
        print(f"FAIL: another archive/restore holds '{args.name}' (lock file). Refusing to race.")
        print(f"       lock: {BACKEND / f'.lock-{args.name}'} (remove only if holder is dead)")
        return 5
    try:
        return _restore_locked(args)
    finally:
        _release_name_lock(args.name)


def _restore_locked(args) -> int:
    meta_path = CATALOG / f"{args.name}.json"
    if not meta_path.exists():
        print(f"FAIL: no catalog entry for '{args.name}'")
        return 2
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dest = Path(args.dest) if args.dest else Path(meta["original_path"])
    archive = Path(meta["archive"])
    # Audit H2 fix: enforce the payload anchor when present. Catalogs written
    # before this field existed (the original 22) fall back to manifest-only
    # verification with an explicit warning — never silent.
    expected_sha = meta.get("archive_sha256")
    if expected_sha:
        actual = sha256_file(archive)
        if actual != expected_sha:
            print(f"FAIL: archive payload hash mismatch (bit-rot or tamper).")
            print(f"  expected {expected_sha}")
            print(f"  actual   {actual}")
            return 3
        print("payload hash: OK")
    else:
        print("WARNING: catalog has no archive_sha256 (pre-audit entry);")
        print("         verifying by file manifest only. Run `scrub` to anchor.")
    print(f"extracting {archive} -> {dest.parent} ...")
    tmp = BACKEND / f".restore-{args.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(archive, "r:zst") as tf:
        tf.extractall(tmp, filter="data")
    restored = tmp / Path(meta["original_path"]).name
    # verify against catalog manifest before installing
    man_path = CATALOG / f"{args.name}.MANIFEST.sha256"
    manifest = {}
    for line in man_path.read_text(encoding="utf-8").splitlines():
        if "  " not in line:
            continue
        h, rel = line.split("  ", 1)
        manifest[rel] = h
    # Audit H3 fix: single-file archives extract to a FILE, not a tree.
    if meta["is_dir"]:
        ok, msg = verify_tree(restored, manifest)
    else:
        exp = manifest.get(Path(meta["original_path"]).name)
        ok = restored.is_file() and exp is not None and sha256_file(restored) == exp
        msg = "1 file identical" if ok else "single-file hash mismatch"
    if not ok:
        print(f"FAIL: restored tree does not match catalog ({msg}). Nothing installed.")
        shutil.rmtree(tmp, ignore_errors=True)
        return 3
    print(f"verified: {msg}")
    replacing_original = dest.resolve() == Path(meta["original_path"]).resolve()
    # Audit H1 fix: a stub-only dir IS the legitimate restore target.
    # Refuse only when dest holds anything beyond our own stub.
    if replacing_original and dest.is_dir():
        extras = [p for p in dest.iterdir() if p.name != STUB_NAME]
        if extras:
            print(f"FAIL: refusing to clobber live path {dest} (contains {extras[:3]})")
            print("       (restore to a temp --dest first, or remove it consciously)")
            shutil.rmtree(tmp, ignore_errors=True)
            return 4
    elif replacing_original and dest.is_file():
        print(f"FAIL: refusing to clobber live file: {dest}")
        shutil.rmtree(tmp, ignore_errors=True)
        return 4
    # Audit M3 fix: --dest must not silently merge/nest into existing paths.
    if not replacing_original and dest.exists():
        print(f"FAIL: --dest already exists: {dest} (refusing to merge/nest).")
        print("       Choose a fresh path, or remove the target consciously.")
        shutil.rmtree(tmp, ignore_errors=True)
        return 4
    dest.parent.mkdir(parents=True, exist_ok=True)
    if replacing_original and dest.exists():
        # Restoring to the recorded hot path: clear stub-only placeholder.
        if dest.is_dir():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    if meta["is_dir"]:
        shutil.move(str(restored), str(dest))
    else:
        # Audit H3 fix: restored IS the file (no double join).
        shutil.move(str(restored), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    if replacing_original:
        stub = (dest / STUB_NAME) if meta["is_dir"] else dest.with_suffix(dest.suffix + ".COLDSTORE")
        if stub.is_file():
            stub.unlink()
    print(f"OK: restored to {dest}")
    return 0


def cmd_scrub(args) -> int:
    """Re-anchor catalogs: compute archive_sha256 for entries lacking it,
    verify every payload against its catalog (audit H2/M1 follow-up)."""
    anchored = checked = failed = 0
    for e in sorted(CATALOG.glob("*.json")):
        m = json.loads(e.read_text(encoding="utf-8"))
        arch = Path(m["archive"])
        if not arch.is_file():
            print(f"FAIL {m['name']}: archive missing on disk")
            failed += 1
            continue
        actual = sha256_file(arch)
        if m.get("archive_sha256"):
            if m["archive_sha256"] != actual:
                print(f"FAIL {m['name']}: payload hash mismatch (bit-rot/tamper)")
                failed += 1
                continue
            checked += 1
        else:
            m["archive_sha256"] = actual
            _atomic_write(e, (json.dumps(m, indent=2) + "\n").encode())
            anchored += 1
            print(f"anchored {m['name']}")
    print(f"scrub done: anchored={anchored} verified={checked} failed={failed}")
    return 1 if failed else 0  # audit N1: exit code must carry failure


def cmd_list(args) -> int:
    entries = sorted(CATALOG.glob("*.json"))
    if not entries:
        entries = sorted(COLDSEARCH.rglob("*.json")) if COLDSEARCH.exists() else []
    if not entries:
        print("(catalog empty)")
        return 0
    for e in entries:
        m = json.loads(e.read_text(encoding="utf-8"))
        saved = m["source_bytes"] - m["archive_bytes"]
        print(f"{m['name']:<28} tier={m['tier']} src={m['source_bytes']/1e6:8.1f}MB "
              f"arc={m['archive_bytes']/1e6:8.1f}MB saved={saved/1e6:8.1f}MB "
              f"files={m['files']}  {m['original_path']}")
    return 0


def cmd_status(args) -> int:
    out = subprocess.run(["df", "-h", str(HOME)], capture_output=True, text=True)
    print(out.stdout.strip())
    total_saved = 0
    for e in sorted(CATALOG.glob("*.json")):
        m = json.loads(e.read_text(encoding="utf-8"))
        total_saved += m["source_bytes"] - m["archive_bytes"]
    print(f"net freed (source - archive): {total_saved} bytes ({total_saved/1e9:.2f} GB)")
    print(f"backend payload on disk: {sum(p.stat().st_size for p in COLDPATH.glob('*'))} bytes")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpEdge Backend Store")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("archive", help="verified cold-archive + delete source")
    pa.add_argument("name")
    pa.add_argument("path")
    pa.add_argument("--tier", choices=["R", "C", "E"], default="C")
    pa.add_argument("--keep", action="store_true", help="archive only, keep source")
    pa.set_defaults(fn=cmd_archive)

    pr = sub.add_parser("restore", help="restore a cold archive to its original path")
    pr.add_argument("name")
    pr.add_argument("--dest", default=None)
    pr.set_defaults(fn=cmd_restore)

    pl = sub.add_parser("list")
    pl.set_defaults(fn=cmd_list)
    ps = sub.add_parser("status")
    ps.set_defaults(fn=cmd_status)

    pscrub = sub.add_parser("scrub", help="anchor+verify every archive payload hash")
    pscrub.set_defaults(fn=cmd_scrub)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
