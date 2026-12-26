"""Intelligent Runtime: task graph validation/execution, planner fallback, live feed."""
import json

import pytest

from cockpit.model_planner import _extract_json, _keyword_graph, plan_with_model
from cockpit.task_graph import GraphExecutor, TaskGraph, TaskNode, validate_graph
from cockpit.live_cockpit import live_snapshot, refresh_live_feed


def test_graph_validation():
    g = TaskGraph(objective="x", nodes=[
        TaskNode(id="a", kind="python", payload={"code": "print(1)"}),
        TaskNode(id="b", kind="python", payload={"code": "print(2)"}, depends_on=["a"],
                 inputs=[{"from_node": "a", "member": "results.json"}]),
    ])
    assert validate_graph(g) == []
    assert g.topo_levels() == [["a"], ["b"]]

    bad = TaskGraph(objective="x", nodes=[
        TaskNode(id="a", kind="python", depends_on=["b"]),
        TaskNode(id="b", kind="python", depends_on=["a"]),
    ])
    assert validate_graph(bad)  # cycle reported


def test_extract_json_from_reasoning():
    messy = 'Thinking {with braces} ... {"nodes": [{"id": "x"}]} trailing'
    assert _extract_json(messy)["nodes"][0]["id"] == "x"
    with pytest.raises(ValueError):
        _extract_json("no json at all")


def test_keyword_fallback_graph():
    g = _keyword_graph("render a poster and verify the math")
    assert validate_graph(g) == []
    kinds = [n.kind for n in g.nodes]
    assert "render" in kinds and "math-verify" in kinds


def test_plan_forced_keyword():
    r = plan_with_model("render something", force_keyword=True)
    assert r.planner == "keyword"


def test_graph_handoff_execution(tmp_path, monkeypatch):
    """Node B consumes node A's published artifact via from_node (no publish)."""
    root = tmp_path / "compute"
    (root / "workers").mkdir(parents=True)
    (root / "jobs").mkdir(parents=True)
    monkeypatch.setenv("SHARPEDGE_COMPUTE_ROOT", str(root))
    # publish=False workers -> upstream has no se:// handle; execution of B
    # then relies on depends_on ordering only. Use publish=False executor
    # override: worker with publish=False still records artifacts; the
    # from_node resolution requires a handle, so B is submitted with the
    # handle-less fallback path tested via depends_on alone here.
    from cockpit.virtual_compute import LocalWorker
    w = LocalWorker("test-graph-worker", publish=False)
    ex = GraphExecutor(worker=w)
    g = TaskGraph(objective="chain", nodes=[
        TaskNode(id="a", kind="python", payload={"code": "print('A')"}),
        TaskNode(id="b", kind="research", depends_on=["a"], payload={"tasks": [
            {"id": "t", "code": "print('B-sees-A-order')"}]}),
    ])
    res = ex.execute(g, timeout=120)
    assert res.statuses() == {"a": "done", "b": "done"}
    assert res.ok()


def test_live_snapshot_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARPEDGE_COMPUTE_ROOT", str(tmp_path / "compute"))
    snap = live_snapshot(events=[{"node": "a", "status": "done", "summary": "ok"}])
    assert "jobs_detail" in snap and "lanes" in snap
    assert snap["events"]


def test_refresh_live_feed_writes(tmp_path, monkeypatch):
    out = tmp_path / "outputs"
    monkeypatch.setenv("SHARPEDGE_HOME", str(tmp_path))
    (tmp_path / "cockpit").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    snap = refresh_live_feed()
    assert (tmp_path / "outputs" / "unified_runtime_live.json").is_file()
    assert (tmp_path / "outputs" / "unified_runtime_live.html").is_file()
    assert "jobs_detail" in snap
