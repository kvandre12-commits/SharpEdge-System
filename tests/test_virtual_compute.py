"""Virtual Compute Network: probe honesty, fabric round-trip, capability gating."""
import json
import os

import pytest

from cockpit.virtual_compute import (
    LocalWorker,
    discover,
    get_job,
    list_jobs,
    list_workers,
    probe_capabilities,
    register_worker,
    submit_job,
)
from cockpit.virtual_storage import search


@pytest.fixture()
def spool(tmp_path, monkeypatch):
    root = tmp_path / "compute"
    (root / "workers").mkdir(parents=True)
    (root / "jobs").mkdir(parents=True)
    monkeypatch.setenv("SHARPEDGE_COMPUTE_ROOT", str(root))
    # isolated spool has no backend tool -> workers publish=False in tests
    return root


def test_probe_is_honest():
    d = probe_capabilities("test-probe-worker")
    assert d["worker_id"] == "test-probe-worker"
    assert d["cpu_count"] >= 1
    assert d["ram_total_bytes"] > 0
    for g in d["gpu"]:
        assert "available" in g  # presence != availability, always labeled


def test_register_and_discover(spool):
    w = LocalWorker("test-worker-a")
    w.register()
    assert any(x["worker_id"] == "test-worker-a" for x in list_workers())
    hits = discover("math-verify")
    assert any(x["worker_id"] == "test-worker-a" for x in hits)
    # GPU discovery must NOT match a CPU-only worker
    assert all(any(g.get("available") for g in x.get("gpu", [])) or "gpu-render" not in x["capabilities"]
               for x in discover("gpu-render"))


def test_math_verify_roundtrip(spool):
    w = LocalWorker("test-worker-a", publish=False)
    w.register()
    jid = submit_job("math-verify", {"checks": [
        {"type": "eval", "expr": "sqrt(2)", "expected": 1.4142135623730951},
        {"type": "eval", "expr": "sin(pi/6)", "expected": 0.5},
    ]}, title="test math")
    assert w.poll_once() == jid
    j = get_job(jid)
    assert j["status"] == "done"
    assert j["result"]["extra"]["verdict"] is True


def test_capability_gate_refuses_incapable(spool):
    cpu_only = LocalWorker("test-cpu-only", publish=False)
    cpu_only.register()
    jid = submit_job("render", {"scene": "gradient", "width": 16, "height": 16},
                     needs={"gpu": True, "capabilities": ["gpu-render"]})
    assert cpu_only.poll_once() is None  # must not steal GPU work
    assert get_job(jid)["status"] == "pending"


def test_render_publishes_png(spool, tmp_path, monkeypatch):
    # publish path needs a local backend root; skip if absent on this host
    from cockpit.storage_interface import configured_roots
    if not configured_roots():
        pytest.skip("no local backend root to publish into")
    w = LocalWorker("test-pub-worker", publish=True)
    w.register()
    jid = submit_job("render", {"scene": "gradient", "width": 32, "height": 24, "seed": 1})
    assert w.poll_once() == jid
    j = get_job(jid)
    assert j["status"] == "done"
    handle = j["result"]["output_handle"]
    assert handle and handle.startswith("se://") and "{sha" not in handle
    hits = search(f"job-{jid}-result")
    assert hits and hits[0].handle == handle


def test_research_parallel(spool):
    w = LocalWorker("test-research", publish=False)
    w.register()
    jid = submit_job("research", {"tasks": [
        {"id": f"t{i}", "code": f"print({i}*{i})"} for i in range(4)]})
    assert w.poll_once() == jid
    j = get_job(jid)
    assert j["status"] == "done"
    assert j["result"]["extra"]["tasks_ok"] == 4


def test_jobs_list_filter(spool):
    submit_job("python", {"code": "print(1)"})
    pending = list_jobs(status="pending")
    assert len(pending) >= 1
    assert all(j["status"] == "pending" for j in pending)
