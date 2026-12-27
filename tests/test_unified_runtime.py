"""Unified Runtime: decomposition, resources, status feed (execution-light)."""
import pytest

from cockpit.unified_runtime import (
    decompose,
    discover_resources,
    discovered_agents,
    runtime_status,
)


def test_decompose_keywords():
    p = decompose("render a mandel poster and verify the math")
    kinds = [s.kind for s in p.steps]
    assert "render" in kinds and "math-verify" in kinds

    p = decompose("blackforge bench please")
    assert p.steps[0].kind == "blackforge-bench"

    p = decompose("prove it with lean")
    assert p.steps[0].kind == "lean-verify"
    assert p.steps[0].needs.get("capabilities") == ["lean"]

    p = decompose("compile a rust binary")
    assert any(s.kind == "compile" for s in p.steps)

    p = decompose("something completely unkeyworded")
    assert p.steps and p.steps[0].kind == "python"  # honest fallback, never empty


def test_resources_shape():
    r = discover_resources()
    assert "workers" in r and "assets_total" in r and "agents" in r
    assert "lean" in r["tools"]  # None on this host is fine; key must exist
    assert "cargo" in r["tools"]


def test_status_feed_shape():
    s = runtime_status()
    assert s["workers"] >= 0
    assert "by_status" in s["jobs"]
    assert "lanes" in s
    lanes = {l["lane"] for l in s["lanes"]}
    assert {"compute", "storage", "agents"} <= lanes


def test_agent_registry_nonempty():
    agents = discovered_agents()
    # Coalition registry lives in ~/.code_puppy/agents (phone host).
    # Clean checkouts/CI legitimately have none -- discovery must then
    # return an empty list honestly, not crash. Non-empty is asserted
    # only where the registry exists.
    import os
    from pathlib import Path
    registry = Path(os.path.expanduser("~/.code_puppy/agents"))
    if registry.is_dir() and any(registry.glob("*.json")):
        assert agents
    else:
        assert agents == []


@pytest.mark.slow
def test_objective_end_to_end(tmp_path, monkeypatch):
    """Tiny objective through the full fabric (isolated spool, no publish)."""
    root = tmp_path / "compute"
    (root / "workers").mkdir(parents=True)
    (root / "jobs").mkdir(parents=True)
    monkeypatch.setenv("SHARPEDGE_COMPUTE_ROOT", str(root))
    from cockpit.unified_runtime import run_objective
    res = run_objective("verify the math", publish=False, timeout=120)
    assert res.results and all(r["status"] == "done" for r in res.results)
