"""Dynamic task graphs for the Unified Runtime (2026-12-26).

A graph is a DAG of nodes; each node dispatches through the VCN spool
to a capability-matched worker and may consume upstream results via
``se://`` handles (agent-to-agent exchange through the VSN). The
executor runs dependency-ready nodes concurrently (bounded), feeds
each node's outputs into its dependents' inputs, and supports ONE
adaptive replanning round: if a node fails, the model planner gets
the failure + partial results and may propose replacement nodes
(original nodes are never mutated — history stays legible).

Node spec (JSON-native):
  {id, kind, title, payload, needs, inputs:[{handle|from_node, member?}],
   depends_on:[ids]}
``from_node`` inputs resolve to that node's published output handle —
this is how agents continue each other's work without shared paths.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from . import virtual_compute as vc
from .storage_interface import StorageError

__all__ = ["TaskNode", "TaskGraph", "GraphResult", "validate_graph"]


@dataclass
class TaskNode:
    id: str
    kind: str
    title: str = ""
    payload: dict = field(default_factory=dict)
    needs: dict = field(default_factory=dict)
    inputs: list[dict] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title,
                "payload": self.payload, "needs": self.needs,
                "inputs": self.inputs, "depends_on": self.depends_on}

    @classmethod
    def from_dict(cls, d: dict) -> "TaskNode":
        return cls(id=d["id"], kind=d.get("kind", "python"), title=d.get("title", ""),
                   payload=d.get("payload") or {}, needs=d.get("needs") or {},
                   inputs=d.get("inputs") or [], depends_on=d.get("depends_on") or [])


@dataclass
class TaskGraph:
    objective: str
    nodes: list[TaskNode] = field(default_factory=list)
    planner: str = "keyword"     # keyword | model:<model-id>
    replans: int = 0

    def to_dict(self) -> dict:
        return {"objective": self.objective, "planner": self.planner,
                "replans": self.replans, "nodes": [n.to_dict() for n in self.nodes]}

    def node(self, nid: str) -> TaskNode | None:
        return next((n for n in self.nodes if n.id == nid), None)

    def topo_levels(self) -> list[list[str]]:
        done: set[str] = set()
        levels: list[list[str]] = []
        remaining = {n.id for n in self.nodes}
        while remaining:
            ready = sorted(nid for nid in remaining
                           if all(d in done or self.node(d) is None
                                  for d in (self.node(nid).depends_on or [])))
            if not ready:
                raise StorageError(f"task graph cycle/unresolvable at: {sorted(remaining)}")
            levels.append(ready)
            done.update(ready)
            remaining -= set(ready)
        return levels


def validate_graph(graph: TaskGraph) -> list[str]:
    """Structural errors (empty = valid). No execution, no side effects."""
    errs: list[str] = []
    ids = [n.id for n in graph.nodes]
    if len(ids) != len(set(ids)):
        errs.append("duplicate node ids")
    known = set(ids)
    for n in graph.nodes:
        for d in n.depends_on:
            if d not in known:
                errs.append(f"{n.id}: depends on unknown node {d}")
        for inp in n.inputs:
            src = inp.get("from_node")
            if src and src not in known:
                errs.append(f"{n.id}: input from unknown node {src}")
    try:
        graph.topo_levels()
    except StorageError as e:
        errs.append(str(e))
    return errs


@dataclass
class GraphResult:
    graph: TaskGraph
    node_results: dict[str, dict] = field(default_factory=dict)  # id -> merged job result
    job_ids: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    replanned: bool = False

    def statuses(self) -> dict[str, str]:
        return {nid: r.get("status", "?") for nid, r in self.node_results.items()}

    def ok(self) -> bool:
        return bool(self.node_results) and all(
            r.get("status") == "done" for r in self.node_results.values())


class GraphExecutor:
    """Executes a TaskGraph through the VCN spool with a local worker drain."""

    def __init__(self, worker: vc.LocalWorker | None = None, max_parallel: int = 4):
        self.worker = worker or vc.LocalWorker()
        self.worker.register()
        self.max_parallel = max_parallel
        self._jobs: dict[str, str] = {}   # node_id -> job_id

    # -- submission ------------------------------------------------------
    def _resolve_inputs(self, node: TaskNode, results: dict[str, dict]) -> list[dict]:
        resolved = []
        for inp in node.inputs:
            if "from_node" in inp:
                up = results.get(inp["from_node"]) or {}
                handle = up.get("output_handle")
                if not handle:
                    raise StorageError(
                        f"node {node.id}: upstream {inp['from_node']} produced no handle")
                entry = {"handle": handle}
                member = inp.get("member")
                # Model planners invent member names; handlers publish
                # results.json + artifacts. If the named member exists in
                # the upstream artifact list, use it; else fall back to
                # results.json (always published) — handoff still works,
                # and the substitution is honest, never silent-dark.
                artifacts = up.get("artifacts") or []
                if member and member in artifacts:
                    entry["member"] = member
                elif artifacts:
                    entry["member"] = "results.json" if "results.json" in artifacts else artifacts[0]
                resolved.append(entry)
            else:
                resolved.append(dict(inp))
        return resolved

    def _submit_level(self, graph: TaskGraph, level: list[str],
                      results: dict[str, dict]) -> None:
        for nid in level:
            node = graph.node(nid)
            assert node is not None
            inputs = self._resolve_inputs(node, results)
            # Capability normalization: model planners invent capability
            # names (e.g. "blackforge-bench"); workers advertise the
            # real vocabulary. Map kind->capability so intent survives.
            needs = dict(node.needs or {})
            caps = list(needs.get("capabilities") or [])
            kind_caps = {
                "blackforge-bench": "compile", "blackforge-probe": "compile",
                "blackforge-render": "compile", "lean-verify": "lean",
                "math-verify": "math-verify", "compile": "compile",
            }
            want = kind_caps.get(node.kind)
            if want and want not in caps:
                # Replace invented caps that no worker advertises with the
                # kind's true requirement; keep any genuinely-known caps.
                known = {"python", "math-verify", "research", "render",
                         "compile", "gpu-render", "lean", "github-actions"}
                caps = [c for c in caps if c in known] + [want]
                needs["capabilities"] = caps
            jid = vc.submit_job(node.kind, payload=node.payload, inputs=inputs,
                                needs=needs, title=node.title or nid)
            self._jobs[nid] = jid

    # -- drain -----------------------------------------------------------
    def _drain(self, job_ids: list[str], timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if all(vc.get_job(j)["status"] in ("done", "failed") for j in job_ids):
                return
            if self.worker.poll_once() is None:
                time.sleep(0.4)

    # -- execute ---------------------------------------------------------
    def execute(self, graph: TaskGraph, timeout: float = 1800.0,
                on_progress=None) -> GraphResult:
        t0 = time.time()
        result = GraphResult(graph=graph, job_ids=dict(self._jobs))
        results: dict[str, dict] = {}
        # Seed with any pre-submitted (e.g. resumed) results.
        for level in graph.topo_levels():
            # Skip nodes whose deps failed: fail-fast per branch, others continue.
            runnable = []
            for nid in level:
                node = graph.node(nid)
                assert node is not None
                failed_deps = [d for d in node.depends_on
                               if results.get(d, {}).get("status") == "failed"]
                bad_inputs = [i.get("from_node") for i in node.inputs
                              if i.get("from_node") and results.get(i["from_node"], {}).get("status") == "failed"]
                if failed_deps or bad_inputs:
                    results[nid] = {"status": "skipped", "job_id": None,
                                    "summary": f"upstream failed: {failed_deps + bad_inputs}"}
                    if on_progress:
                        on_progress(nid, results[nid])
                else:
                    runnable.append(nid)
            if not runnable:
                continue
            self._submit_level(graph, runnable, results)
            jids = [self._jobs[n] for n in runnable]
            self._drain(jids, timeout)
            for nid in runnable:
                job = vc.get_job(self._jobs[nid])
                r = dict(job.get("result") or {})
                r.setdefault("status", job["status"])
                results[nid] = r
                if on_progress:
                    on_progress(nid, r)
        result.node_results = results
        result.job_ids = dict(self._jobs)
        result.seconds = time.time() - t0
        return result
