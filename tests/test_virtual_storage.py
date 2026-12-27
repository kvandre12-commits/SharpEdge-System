"""Virtual Storage Network: search, streaming, lazy fetch+cache, expansion."""
import json
import shutil
from pathlib import Path

import pytest

from cockpit.storage_interface import StorageError, list_assets, register_root as _rr
from cockpit.virtual_storage import (
    cache_stats,
    evict_cache,
    fetch,
    open_member,
    search,
)


@pytest.fixture(scope="module")
def small_asset():
    assets = [a for a in list_assets() if a.files <= 300]
    if not assets:
        pytest.skip("no small asset on this host")
    return assets[0]


def _first_member(asset):
    man = asset.archive_path.parent.parent / "catalog" / f"{asset.name}.MANIFEST.sha256"
    return man.read_text().splitlines()[0].split("  ", 1)[1]


def test_search_modes():
    # Clean-checkout honest (QF-II port): an empty namespace is a legal
    # state (fresh clone, CI). Discovery assertions only apply when the
    # host actually has assets; the empty-result contract always does.
    all_assets = search()
    if all_assets:
        hits = search("*engine*")
        # Host-dependent: a store with assets may legitimately have no
        # *engine* asset. Filter correctness is what matters here.
        assert all("engine" in (a.name + a.original_path).lower() for a in hits)
        hits = search("", tier="C")
        assert all(a.tier == "C" for a in hits)
    assert search("zzz-no-such-asset-zzz") == []


def test_stream_member_verified(small_asset):
    rel = _first_member(small_asset)
    with open_member(small_asset.handle, rel) as f:
        data = f.read()
    assert len(data) > 0  # EOF manifest check inside reader passed


def test_stream_missing_member_refuses(small_asset):
    with pytest.raises(StorageError, match="not found"):
        open_member(small_asset.handle, "no/such/member.bin")


def test_fetch_cache_roundtrip(small_asset):
    rel = _first_member(small_asset)
    p1 = fetch(small_asset.handle, rel)
    assert p1.is_file()
    p2 = fetch(small_asset.handle, rel)  # verified cache hit
    assert p1 == p2
    evict_cache(max_age_seconds=-1)  # leave no cache debris


def test_register_root_validation(tmp_path):
    with pytest.raises(StorageError, match="not a backend root"):
        _rr("external", tmp_path)
    # valid layout joins the namespace
    root = tmp_path / "ext"
    (root / "cold").mkdir(parents=True)
    (root / "catalog").mkdir()
    from cockpit.storage_interface import registered_root_kinds
    before = registered_root_kinds()
    # register via public API in virtual_storage namespace
    from cockpit.virtual_storage import register_root
    register_root("external", root)
    assert "external" in registered_root_kinds()
    from cockpit.storage_interface import _EXTRA_ROOTS
    _EXTRA_ROOTS.remove([r for r in _EXTRA_ROOTS if r.path == root][0])


def test_cache_stats_shape():
    stats = cache_stats()
    assert isinstance(stats, dict)
    for v in stats.values():
        assert "cache_bytes" in v and "cache_files" in v
