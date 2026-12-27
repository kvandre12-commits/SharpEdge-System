"""Unified storage interface: discovery, handles, writer guard, retrieve."""
import json
import tarfile
from pathlib import Path

import pytest

from cockpit.storage_interface import (
    StorageError,
    active_writers,
    configured_roots,
    list_assets,
    parse_handle,
    resolve,
    retrieve,
)


@pytest.fixture(scope="module")
def roots():
    r = configured_roots()
    if not r:
        pytest.skip("no storage roots configured on this host")
    return r


def test_roots_include_local(roots):
    assert any(r.kind == "local" for r in roots)


def test_discover_assets(roots):
    assets = list_assets()
    assert len(assets) >= 1
    for a in assets:
        assert a.handle.startswith(f"se://{a.backend}/{a.name}@")
        assert len(a.archive_sha256) == 64
        assert a.archive_path.is_file()


def test_handle_roundtrip(roots):
    a = list_assets()[0]
    backend, name, hash16 = parse_handle(a.handle)
    assert (backend, name) == (a.backend, a.name)
    assert hash16 == a.archive_sha256[:16]
    assert resolve(a.handle).name == a.name
    # name-only and hash-only forms resolve to the same asset
    assert resolve(f"se://{a.backend}/{a.name}").archive_sha256 == a.archive_sha256
    assert resolve(f"se://{a.backend}/{a.name}@{hash16}").name == a.name


def test_bad_handles_refuse():
    for bad in ("", "http://x/y", "se://local/", "se:///nope", "se://local/bad@zz"):
        with pytest.raises(StorageError):
            parse_handle(bad)


def test_retrieve_verify_only(roots):
    a = list_assets()[0]
    p = retrieve(a.handle)  # no dest: verified archive path, no mutation
    assert p == a.archive_path and p.is_file()


def test_retrieve_to_dest_and_verify(roots, tmp_path):
    a = [x for x in list_assets() if x.files <= 300]
    if not a:
        pytest.skip("no small asset for retrieve test")
    dest = tmp_path / "restored"
    out = retrieve(a[0].handle, dest)
    assert out == dest and dest.is_dir()
    # regular files present and non-empty count matches catalog
    n = sum(1 for p in dest.rglob("*") if p.is_file())
    assert n == a[0].files


def test_retrieve_refuses_existing_dest(roots, tmp_path):
    a = list_assets()[0]
    dest = tmp_path / "occupied"
    dest.mkdir()
    (dest / "precious.txt").write_text("keep me")
    with pytest.raises(StorageError):
        retrieve(a.handle, dest)
    assert (dest / "precious.txt").read_text() == "keep me"


def test_writer_guard_shape():
    w = active_writers()
    assert isinstance(w, list)  # [] when clear, lines when alive


def test_tampered_archive_refuses(roots, tmp_path, monkeypatch):
    """Bit-rot in the payload must refuse resolution, not return bytes."""
    a = list_assets()[0]
    fake = tmp_path / a.archive_path.name
    fake.write_bytes(a.archive_path.read_bytes()[:4096] + b"X" * 4096)
    # point the catalog at the tampered copy via a shadow root
    shadow = tmp_path / "backend"
    (shadow / "cold").mkdir(parents=True)
    (shadow / "catalog").mkdir()
    fake.replace(shadow / "cold" / a.archive_path.name)
    meta = {
        "name": a.name, "tier": a.tier, "archive": str(shadow / "cold" / a.archive_path.name),
        "archive_bytes": (shadow / "cold" / a.archive_path.name).stat().st_size,
        "source_bytes": a.source_bytes, "files": a.files,
        "original_path": a.original_path, "archive_sha256": a.archive_sha256,
    }
    (shadow / "catalog" / f"{a.name}.json").write_text(json.dumps(meta))
    monkeypatch.setenv("SHARPEDGE_STORAGE_LOCAL", str(shadow))
    with pytest.raises(StorageError, match="hash mismatch"):
        resolve(f"se://local/{a.name}")
