"""QF5 dependency graph with automatic downstream invalidation.

Nodes are typed (observation / metric / assumption / gate / conclusion /
verdict). Edges point dependency -> dependent ("feeds"). When a node
becomes stale, missing, revised, or contested, every transitive
dependent downstream is invalidated with a recorded reason — silently
inheriting a conclusion from a dead input is structurally impossible.

Doctrine: Missing != null != zero, enforced in the value taxonomy too.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict, deque
from enum import Enum


class NodeKind(str, Enum):
    OBSERVATION = "observation"    # raw sourced datum (price row, filing fact)
    METRIC = "metric"              # derived computation (52w low, RV, corr)
    ASSUMPTION = "assumption"      # declared input (threshold, sigma, date)
    GATE = "gate"                  # research gate verdict
    CONCLUSION = "conclusion"      # research conclusion
    VERDICT = "verdict"            # final multi-axis verdict


class NodeState(str, Enum):
    VALID = "valid"
    STALE = "stale"
    MISSING = "missing"        # upstream datum absent (never coerced to 0)
    REVISED = "revised"        # upstream value changed since dependent computed
    CONTESTED = "contested"    # independent verifier disputes it
    UNKNOWN = "unknown"        # evidence unavailable; verdict withheld
    SUPERSEDED = "superseded"  # replaced by a newer node version
    INVALIDATED = "invalidated"  # downstream of a bad upstream (propagated)


STATE_SEVERITY = {
    NodeState.VALID: 0,
    NodeState.STALE: 1,
    NodeState.SUPERSEDED: 1,
    NodeState.REVISED: 2,
    NodeState.CONTESTED: 2,
    NodeState.MISSING: 3,
    NodeState.UNKNOWN: 3,
    NodeState.INVALIDATED: 4,
}


class DepGraph:
    """Directed acyclic graph: raw observations -> metrics -> gates ->
    conclusions -> verdicts. Invalidates downstream on upstream decay."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict] = {}
        self._children: dict[str, set[str]] = defaultdict(set)  # feeds
        self._parents: dict[str, set[str]] = defaultdict(set)  # depends on

    # ------------------------------------------------------------ build
    def add_node(self, node_id: str, *, kind: NodeKind | str, label: str = "",
                 value=None, unit: str = "", source: str = "",
                 observed_at: str = "", valid_until: str = "",
                 as_of: str = "", meta: dict | None = None) -> dict:
        if node_id in self._nodes:
            raise ValueError(f"duplicate node id: {node_id}")
        node = {
            "id": node_id,
            "kind": NodeKind(kind).value,
            "label": label or node_id,
            "value": value,
            "unit": unit,
            "source": source,
            "observed_at": observed_at,
            "valid_until": valid_until,
            "as_of": as_of,
            "state": NodeState.VALID.value,
            "invalidation_reasons": [],
            "meta": meta or {},
        }
        self._nodes[node_id] = node
        return node

    def add_edge(self, *, feeds: str, depends_on: str) -> None:
        """`feeds` depends on `depends_on` (depends_on is upstream)."""
        for n in (feeds, depends_on):
            if n not in self._nodes:
                raise KeyError(f"unknown node: {n}")
        if feeds == depends_on:
            raise ValueError("self-loop forbidden")
        # Cycle safety at insertion time (review defect #1c): rejecting
        # here means the graph can never silently become cyclic;
        # assert_acyclic() remains as a belt-and-braces check.
        if feeds == depends_on or depends_on in self.transitive_dependents(feeds):
            raise ValueError(
                f"edge {depends_on} -> {feeds} would create a cycle")
        self._children[depends_on].add(feeds)
        self._parents[feeds].add(depends_on)

    def set_value(self, node_id: str, value, *, observed_at: str = "",
                  valid_until: str = "") -> dict:
        """Change a node's value AND invalidate downstream atomically.

        Returns the taint report from mark(). Identical-value sets are
        no-ops returning an empty report. This is the ONLY sanctioned
        way to mutate a node's value after edges exist."""
        n = self._nodes[node_id]
        changed = n["value"] != value or (
            observed_at and observed_at != n["observed_at"]) or (
            valid_until and valid_until != n["valid_until"])
        if not changed:
            return {"seed": node_id, "seed_state": n["state"],
                    "reason": "set_value no-op (identical)", "invalidated": []}
        n["value"] = value
        if observed_at:
            n["observed_at"] = observed_at
        if valid_until:
            n["valid_until"] = valid_until
        # INVARIANT (defect fix, PR #41 review): a value change IS a
        # revision. The seed goes REVISED and every transitive dependent
        # is INVALIDATED in the same call — there is no call order in
        # which dependents silently keep stale conclusions. Setting the
        # identical value is a no-op (no spurious invalidation).
        return self.mark(node_id, NodeState.REVISED,
                         f"value revised via set_value: {value!r}")

    def get(self, node_id: str) -> dict:
        # Defensive copy: callers must not be able to poke state/value
        # directly and bypass invalidation (review defect #1b). The
        # conductor's revalidation path uses revalidate(), not pokes.
        return copy.deepcopy(self._nodes[node_id])

    def nodes(self) -> list[dict]:
        return [copy.deepcopy(self._nodes[k]) for k in sorted(self._nodes)]

    # ------------------------------------------------------------ decay
    def _set_state(self, node_id: str, state: NodeState, reason: str) -> bool:
        n = self._nodes[node_id]
        cur = NodeState(n["state"])
        if STATE_SEVERITY[state] > STATE_SEVERITY[cur]:
            n["state"] = state.value
            n["invalidation_reasons"].append(reason)
            return True
        if state != cur and state.value not in n["invalidation_reasons"]:
            n["invalidation_reasons"].append(f"{state.value}: {reason}")
        return False

    def mark(self, node_id: str, state: NodeState | str, reason: str) -> dict:
        """Mark a node decayed and propagate invalidation downstream.
        Returns the taint report {seed, invalidated: [...]}."""
        state = NodeState(state)
        self._set_state(node_id, state, reason)
        invalidated: list[str] = []
        queue: deque[str] = deque(self._children.get(node_id, ()))
        seen: set[str] = set()
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            changed = self._set_state(cur, NodeState.INVALIDATED,
                                      f"upstream {node_id} -> {state.value}")
            if changed:
                invalidated.append(cur)
            queue.extend(self._children.get(cur, ()))
        return {"seed": node_id, "seed_state": state.value,
                "reason": reason, "invalidated": sorted(invalidated)}

    def mark_missing(self, node_id: str, reason: str = "upstream absent") -> dict:
        return self.mark(node_id, NodeState.MISSING, reason)

    def mark_stale(self, node_id: str, reason: str = "past valid_until") -> dict:
        return self.mark(node_id, NodeState.STALE, reason)

    def mark_revised(self, node_id: str, reason: str = "upstream revised") -> dict:
        return self.mark(node_id, NodeState.REVISED, reason)

    def sweep_stale(self, as_of: str) -> list[dict]:
        """Invalidate every node whose valid_until < as_of (and propagate)."""
        reports = []
        for node in list(self._nodes.values()):
            vu = node.get("valid_until") or ""
            if vu and vu < as_of and node["state"] == NodeState.VALID.value:
                reports.append(self.mark_stale(
                    node["id"], f"valid_until {vu} < as_of {as_of}"))
        return reports

    def supersede(self, old_id: str, new_id: str, reason: str) -> dict:
        """Replace a node: old becomes SUPERSEDED, dependents re-point and
        are INVALIDATED until recomputed against the new node."""
        if old_id not in self._nodes or new_id not in self._nodes:
            raise KeyError("supersede needs both nodes present")
        self._nodes[old_id]["state"] = NodeState.SUPERSEDED.value
        self._nodes[old_id]["invalidation_reasons"].append(reason)
        report = self.mark(old_id, NodeState.REVISED,
                           f"superseded by {new_id}: {reason}")
        # dependents now consume the new node as well — cycle-checked:
        # if new depends (transitively) on any of old's dependents, the
        # re-point would close a loop; refuse instead of corrupting.
        deps_of_new = set(self.transitive_dependencies(new_id))
        tainted = self.transitive_dependents(old_id)
        clash = sorted(set(tainted) & (deps_of_new | {old_id}))
        if clash:
            raise ValueError(
                f"supersede {old_id}->{new_id} would create a cycle "
                f"via {clash}; refusing")
        for child in list(self._children.get(old_id, ())):
            self.add_edge(feeds=child, depends_on=new_id)
        return report

    # ------------------------------------------------------------ queries
    def dependents(self, node_id: str) -> list[str]:
        return sorted(self._children.get(node_id, ()))

    def dependencies(self, node_id: str) -> list[str]:
        return sorted(self._parents.get(node_id, ()))

    def transitive_dependents(self, node_id: str) -> list[str]:
        seen: set[str] = set()
        queue: deque[str] = deque(self._children.get(node_id, ()))
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            queue.extend(self._children.get(cur, ()))
        return sorted(seen)

    def transitive_dependencies(self, node_id: str) -> list[str]:
        seen: set[str] = set()
        queue: deque[str] = deque(self._parents.get(node_id, ()))
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            queue.extend(self._parents.get(cur, ()))
        return sorted(seen)

    def revalidate(self, node_id: str, reason: str) -> None:
        """Return a node to VALID after recomputation against current
        inputs. The sanctioned replacement for direct state pokes;
        the reason is recorded in the audit trail."""
        n = self._nodes[node_id]
        n["state"] = NodeState.VALID.value
        n["invalidation_reasons"].append(f"revalidated: {reason}")

    def is_valid(self, node_id: str) -> bool:
        return self._nodes[node_id]["state"] == NodeState.VALID.value

    def worst_upstream_state(self, node_id: str) -> str:
        """Worst (highest-severity) state among transitive dependencies."""
        worst = NodeState.VALID
        seen: set[str] = set()
        queue: deque[str] = deque(self._parents.get(node_id, ()))
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            st = NodeState(self._nodes[cur]["state"])
            if STATE_SEVERITY[st] > STATE_SEVERITY[worst]:
                worst = st
            queue.extend(self._parents.get(cur, ()))
        return worst.value

    def topological_order(self) -> list[str]:
        """Upstream-before-downstream order; raises on cycles."""
        indeg = {n: len(self._parents.get(n, ())) for n in self._nodes}
        queue = deque(sorted(n for n, d in indeg.items() if d == 0))
        order: list[str] = []
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for child in sorted(self._children.get(cur, ())):
                indeg[child] -= 1
                if indeg[child] == 0:
                    queue.append(child)
        if len(order) != len(self._nodes):
            cyclic = sorted(set(self._nodes) - set(order))
            raise ValueError(f"dependency cycle involving: {cyclic}")
        return order

    def assert_acyclic(self) -> None:
        self.topological_order()

    def summary(self) -> dict:
        counts: dict[str, int] = defaultdict(int)
        kinds: dict[str, int] = defaultdict(int)
        for n in self._nodes.values():
            counts[n["state"]] += 1
            kinds[n["kind"]] += 1
        return {"nodes": len(self._nodes), "by_state": dict(counts),
                "by_kind": dict(kinds)}

    # ------------------------------------------------------------ export
    def to_dict(self) -> dict:
        return {
            "schema": "qf5-depgraph/1.0",
            "nodes": self.nodes(),
            "edges": sorted(
                ({"feeds": c, "depends_on": p}
                 for p, kids in self._children.items() for c in kids),
                key=lambda e: (e["depends_on"], e["feeds"])),
            "summary": self.summary(),
        }

    def canonical_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True,
                             separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode()).hexdigest()
