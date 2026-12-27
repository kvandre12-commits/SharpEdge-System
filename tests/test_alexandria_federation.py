"""Alexandria federation: residency lifecycle, hash guard, commission promotion."""
import hashlib

import pytest

from cockpit import alexandria as ax
from cockpit.alexandria_federation import (
    federation_stats,
    init_federation,
    register_remote,
    residency_of,
)
from cockpit.alexandria_commissions import commission, complete


@pytest.fixture()
def fed(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARPEDGE_HOME", str(tmp_path))
    (tmp_path / "cockpit").mkdir()
    (tmp_path / "data").mkdir()
    init_federation()
    ax.add_entry({"id": "fed-test", "cls": "usable", "title": "Fed Test Asset",
                  "category": "materials", "license": "cc0",
                  "attribution": "test"}, replace=True)
    ax.add_entry({"id": "fed-concept", "cls": "concept", "title": "Rotated Arm Thing",
                  "category": "character", "license": "unknown",
                  "missing_capability": "joint rotation frames",
                  "engine_compat": "needs-rotation"}, replace=True)
    return tmp_path


def test_residency_lifecycle(fed):
    sha = hashlib.sha256(b"payload").hexdigest()
    register_remote("fed-test", url="https://example.invalid/x.bin", sha256=sha, size=7)
    assert residency_of("fed-test") == "remote_only"
    st = federation_stats()
    assert st["by_residency"]["remote_only"]["count"] >= 1


def test_commission_promotes_concepts(fed):
    rec = commission("rotated-geometry", "fed-concept")
    assert rec["status"] == "open"
    out = complete("rotated-geometry", evidence="test evidence")
    assert "fed-concept" in out["promoted_entries"]
    assert ax.get("fed-concept")["cls"] == "recipe"


def test_materialize_hash_guard(fed, monkeypatch):
    """Wrong-bytes download must refuse materialization (no residency bump)."""
    import cockpit.alexandria_federation as fedmod

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return b"wrong-bytes"

    monkeypatch.setattr(fedmod.urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResp())
    register_remote("fed-test", url="https://example.invalid/x.bin",
                    sha256=hashlib.sha256(b"right-bytes").hexdigest(), size=11)
    with pytest.raises(Exception):
        fedmod.materialize("fed-test")
    assert residency_of("fed-test") == "remote_only"
