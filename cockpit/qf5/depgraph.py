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


class RevalidationError(ValueError):
    """revalidate() refused: upstream not valid, bound evidence does
    not match the node's current value / dependency versions, or a
    MISSING node was offered as revalidatable. Graph unchanged."""


def _value_fingerprint(value) -> str:
    """Stable fingerprint binding revalidation evidence to VALUES."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class DepGraph:
    """Directed acyclic graph: raw observations -> metrics -> gates ->
    conclusions -> verdicts. Invalidates downstream on upstream decay."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict] = {}
        self._children: dict[str, set[str]] = defaultdict(set)  # feeds
        self._parents: dict[str, set[str]] = defaultdict(set)  # depends on

    # ------------------------------------------------------------ build
    def _check_invariants(self) -> None:
        """Graph-wide invariant sweep (Alpha). Runs after every public
        mutation. Raises AssertionError on any violation — a violated
        invariant is a programming error, never silently tolerated.
        Checks: no self-edges, no cycles, no VALID-with-None-value,
        parents/children adjacency consistent both ways."""
        for nid, node in self._nodes.items():
            if nid in self._children.get(nid, ()):
                raise AssertionError(f"invariant: self-edge on {nid}")
            if nid in self._parents.get(nid, ()):
                raise AssertionError(f"invariant: self-parent on {nid}")
            if node["state"] == NodeState.VALID.value and node["value"] is None:
                raise AssertionError(
                    f"invariant: {nid} is VALID with value None")
        for parent, kids in self._children.items():
            for kid in kids:
                if kid not in self._nodes or parent not in self._parents.get(kid, ()):
                    raise AssertionError(
                        f"invariant: asymmetric edge {parent}->{kid}")
        for kid, parents in self._parents.items():
            for parent in parents:
                if kid not in self._children.get(parent, ()):
                    raise AssertionError(
                        f"invariant: asymmetric parent {parent}->{kid}")
        self.topological_order()  # raises ValueError on any cycle

    def verify_invariants(self) -> None:
        """Public read-only invariant check (also run internally after
        every mutation)."""
        self._check_invariants()

    def _dependency_versions(self, node_id: str) -> dict:
        """{ancestor_id: value_fingerprint} for transitive upstreams —
        the version set revalidation evidence must bind to."""
        return {a: _value_fingerprint(self._nodes[a]["value"])
                for a in self.transitive_dependencies(node_id)}

    def _rollback(self, snapshot) -> None:
        nodes, children, parents = snapshot
        self._nodes = copy.deepcopy(nodes)
        self._children = defaultdict(set, {k: set(v) for k, v in children.items()})
        self._parents = defaultdict(set, {k: set(v) for k, v in parents.items()})

    def _snapshot(self):
        return (copy.deepcopy(self._nodes),
                {k: set(v) for k, v in self._children.items()},
                {k: set(v) for k, v in self._parents.items()})

    def add_node(self, node_id: str, *, kind: NodeKind | str, label: str = "",
                 value=None, unit: str = "", source: str = "",
                 observed_at: str = "", valid_until: str = "",
                 as_of: str = "", meta: dict | None = None) -> dict:
        """Create a node under defensive ownership (A1-1/A1-2).

        - value/meta are deep-copied in; the returned dict is a copy
          out. No external reference can mutate graph state.
        - A node born with value=None is MISSING, never VALID
          (Missing != valid-looking absence).
        - Returns a defensive copy, not the live internal dict."""
        if node_id in self._nodes:
            raise ValueError(f"duplicate node id: {node_id}")
        node = {
            "id": node_id,
            "kind": NodeKind(kind).value,
            "label": label or node_id,
            "value": copy.deepcopy(value),
            "unit": unit,
            "source": source,
            "observed_at": observed_at,
            "valid_until": valid_until,
            "as_of": as_of,
            "state": (NodeState.MISSING.value if value is None
                      else NodeState.VALID.value),
            "invalidation_reasons": (
                ["born missing: value is None"] if value is None else []),
            "meta": copy.deepcopy(meta) if meta else {},
            # Alpha refinement: NO node is born computed. A value at
            # creation is a draft until sealed via set_value /
            # revalidate / mark_computed (the conductor seals each node
            # once its dependencies are wired). Late-edge taint
            # (Alpha-4) applies only to sealed results — wiring edges
            # during construction is not a post-hoc input change.
            "computed": False,
        }
        self._nodes[node_id] = node
        self._check_invariants()
        return copy.deepcopy(node)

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
        # ALPHA-4: attaching a new input to a COMPUTED node invalidates
        # its sealed result — it was computed WITHOUT this dependency.
        # Wiring edges onto a not-yet-computed node is construction,
        # not a late change. A1-6 sick-upstream taint applies on ANY
        # attach regardless of computed status.
        if self._nodes[feeds].get("computed"):
            self._set_state(
                feeds, NodeState.INVALIDATED,
                f"new dependency attached: {depends_on} (prior result "
                f"computed without this input)")
            self._propagate(feeds, NodeState.REVISED,
                            f"{depends_on} attached to {feeds}")
        # A1-6: linking onto an already-sick upstream — record that
        # specific cause too (dependent is already INVALIDATED above).
        up_state = NodeState(self._nodes[depends_on]["state"])
        if up_state != NodeState.VALID:
            self._set_state(
                feeds, NodeState.INVALIDATED,
                f"linked to {up_state.value} upstream {depends_on} "
                f"via add_edge")
        self._check_invariants()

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
        # ALPHA-2: deep-copy the incoming value — caller-side mutation
        # of the passed object must never alias graph state.
        n["value"] = copy.deepcopy(value)
        n["computed"] = value is not None
        if observed_at:
            n["observed_at"] = observed_at
        if valid_until:
            n["valid_until"] = valid_until
        # INVARIANT (defect fix, PR #41 review): a value change IS a
        # revision. The seed goes REVISED and every transitive dependent
        # is INVALIDATED in the same call — there is no call order in
        # which dependents silently keep stale conclusions. Setting the
        # identical value is a no-op (no spurious invalidation).
        # A1-2: setting None makes the node MISSING, not REVISED-with-
        # a-value — missing data must not masquerade as a revision.
        state = NodeState.MISSING if value is None else NodeState.REVISED
        report = self.mark(node_id, state,
                           f"value revised via set_value: {value!r}")
        self._check_invariants()
        return report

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
        # AUDIT FIX: record the reason even when severity does not rise
        # (previously only `"{state}: {reason}"` was appended, hiding
        # the upstream cause). Always keep the causal chain verbatim.
        if reason not in n["invalidation_reasons"]:
            n["invalidation_reasons"].append(reason)
        return False

    def _propagate(self, seed: str, state: NodeState, reason: str) -> list[str]:
        """Invalidate transitive dependents of seed (shared by mark/
        add_edge/supersede). Reason strings name the FULL path cause:
        the direct upstream that carries the taint, not just the seed."""
        invalidated: list[str] = []
        queue: deque[tuple[str, str]] = deque(
            (c, seed) for c in self._children.get(seed, ()))
        seen: set[str] = set()
        while queue:
            cur, via = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            already = (self._nodes[cur]["state"]
                       == NodeState.INVALIDATED.value)
            changed = self._set_state(
                cur, NodeState.INVALIDATED,
                f"upstream {via} -> {state.value}: {reason}")
            # Report every tainted node touched, newly OR previously
            # (e.g. tainted at add_edge time onto a born-MISSING node):
            # the report must never understate the blast radius.
            if changed or already:
                invalidated.append(cur)
            queue.extend((c, cur) for c in self._children.get(cur, ()))
        return sorted(invalidated)

    def mark(self, node_id: str, state: NodeState | str, reason: str) -> dict:
        """Mark a node decayed and propagate invalidation downstream.
        Returns the taint report {seed, invalidated: [...]}."""
        state = NodeState(state)
        self._set_state(node_id, state, reason)
        invalidated = self._propagate(node_id, state, reason)
        self._check_invariants()
        return {"seed": node_id, "seed_state": state.value,
                "reason": reason, "invalidated": invalidated}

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
        """Atomically replace old with new (A1-4/A1-5).

        VALIDATE EVERYTHING FIRST: both nodes exist, old != new, and
        re-pointing old's dependents onto new closes no cycle. Any
        refusal raises BEFORE any mutation — canonical_hash() is
        byte-identical after a refused supersede.

        On success: dependents are REWIRED old -> new (the obsolete
        edge is removed, not retained), old becomes SUPERSEDED, and
        the rewired dependents are INVALIDATED until recomputed
        against new. Returns the taint report."""
        if old_id not in self._nodes or new_id not in self._nodes:
            raise KeyError("supersede needs both nodes present")
        if old_id == new_id:
            raise ValueError("cannot supersede a node with itself")
        deps_of_new = set(self.transitive_dependencies(new_id))
        # ALPHA-3: new must not be old itself NOR a dependent of old
        # (direct or transitive): superseding A with its dependent B
        # would rewire B onto itself (B -> B). Clash set includes the
        # dependents-of-old ∩ ({new} ∪ deps(new)) plus new ∈ deps-of-old.
        tainted = self.transitive_dependents(old_id)
        clash = sorted((set(tainted) & (deps_of_new | {old_id}))
                       | ({new_id} if new_id in tainted else set()))
        if clash:
            raise ValueError(
                f"supersede {old_id}->{new_id} would create a cycle "
                f"via {clash}; refusing")
        # ---- validation complete; mutate below this line only ----
        direct = sorted(self._children.get(old_id, ()))
        for child in direct:
            self._children[old_id].discard(child)
            self._parents[child].discard(old_id)
            self._children[new_id].add(child)
            self._parents[child].add(new_id)
        self._nodes[old_id]["state"] = NodeState.SUPERSEDED.value
        self._nodes[old_id]["invalidation_reasons"].append(reason)
        hit = self._propagate(
            new_id, NodeState.REVISED,
            f"superseded {old_id} -> {new_id}: {reason}")
        self._set_state(new_id, NodeState.REVISED,
                        f"supersedes {old_id}: {reason}")
        self._check_invariants()
        return {"seed": old_id, "seed_state": NodeState.SUPERSEDED.value,
                "reason": reason,
                "rewired": direct, "invalidated": hit}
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

    def revalidate(self, node_id: str, reason: str, *,
                   evidence: str = "", evidence_value=None,
                   evidence_versions: dict | None = None) -> None:
        """Return a node to VALID — bound to recomputation (Alpha).

        Refuses (RevalidationError, graph unchanged) when:
          - the node itself is MISSING (a missing root cannot be
            revalidated into existence; supply a value via set_value
            first), or
          - evidence_value does not match the node's current value
            (evidence must bind THE recomputed value), or
          - evidence_versions (dependency fingerprints supplied by the
            caller) differs from the current transitive-upstream
            fingerprints (evidence must bind CURRENT versions), or
          - any transitive upstream is not VALID, or
          - evidence text is empty.
        On success the reason, evidence, value fingerprint and the
        bound dependency versions are recorded verbatim."""
        n = self._nodes[node_id]
        if n["value"] is None and evidence_value is None:
            # Omega property find: a None-valued node in ANY non-VALID
            # state (missing/revised/invalidated) cannot be revalidated
            # without bound value evidence — VALID-with-None is the one
            # state the invariant sweep forbids outright.
            raise RevalidationError(
                f"revalidate({node_id}) refused: node value is None and "
                f"no evidence_value supplied")
        if n["state"] == NodeState.MISSING.value:
            # ALPHA-1 refinement: a MISSING node may be repaired ONLY by
            # bound evidence carrying a concrete recomputed value
            # (evidence_value is not None). A bare nonempty string —
            # the round-3 counterexample — is refused. On repair the
            # value is installed (deep-copied) and downstream tainted.
            if evidence_value is None:
                raise RevalidationError(
                    f"revalidate({node_id}) refused: node is MISSING and "
                    f"no evidence_value supplied; a missing root cannot "
                    f"be revalidated by a bare string — supply the "
                    f"recomputed value")
            n["value"] = copy.deepcopy(evidence_value)
            n["computed"] = True
            n["state"] = NodeState.VALID.value
            n["invalidation_reasons"].append(
                f"revalidated-from-missing: {reason} | evidence: "
                f"{evidence} | value_fp={_value_fingerprint(n['value'])} "
                f"| dep_versions={self._dependency_versions(node_id)}")
            self._propagate(node_id, NodeState.REVISED,
                            f"{node_id} repaired from MISSING")
            self._check_invariants()
            return
        if evidence_value is not None and evidence_value != n["value"]:
            raise RevalidationError(
                f"revalidate({node_id}) refused: evidence_value "
                f"{evidence_value!r} != current node value "
                f"{n['value']!r} (evidence must bind the recomputed value)")
        current_versions = self._dependency_versions(node_id)
        if evidence_versions is not None and dict(evidence_versions) != current_versions:
            raise RevalidationError(
                f"revalidate({node_id}) refused: evidence_versions do "
                f"not match current dependency versions "
                f"(evidence must bind current upstream versions)")
        if not evidence or not str(evidence).strip():
            raise RevalidationError(
                f"revalidate({node_id}) refused: recomputation evidence "
                f"required (got empty evidence)")
        worst = self.worst_upstream_state(node_id)
        if worst != NodeState.VALID.value:
            raise RevalidationError(
                f"revalidate({node_id}) refused: worst upstream state "
                f"is {worst}; revalidate/recompute upstream first")
        n["state"] = NodeState.VALID.value
        n["computed"] = True
        n["invalidation_reasons"].append(
            f"revalidated: {reason} | evidence: {evidence} | "
            f"value_fp={_value_fingerprint(n['value'])} | "
            f"dep_versions={current_versions}")
        self._check_invariants()

    def mark_computed(self, node_id: str, evidence: str = "") -> None:
        """Seal a node's current value as a computed result (Alpha).
        Subsequent add_edge attachments to it will taint it (Alpha-4).
        The conductor seals each node once its metric is written."""
        n = self._nodes[node_id]
        if n["value"] is None:
            raise ValueError(f"cannot mark-computed {node_id}: value is None")
        n["computed"] = True
        if evidence:
            n["invalidation_reasons"].append(
                f"sealed-computed: {evidence}")
        self._check_invariants()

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
