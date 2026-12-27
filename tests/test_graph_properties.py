"""Omega property tests: randomized mutation sequences must preserve
graph invariants after EVERY public call, and refused operations must
leave canonical_hash unchanged. Deterministic seeds (reproducible)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.qf5.depgraph import DepGraph, NodeKind, RevalidationError  # noqa: E402


def test_random_mutation_sequences_preserve_invariants():
    for seed in (20261227, 42, 7):
        rng = random.Random(seed)
        g = DepGraph()
        ids = []
        for i in range(8):
            nid = f"n{i}"
            val = rng.choice([None, 1.0, 2.5, "x", [1]])
            g.add_node(nid, kind=NodeKind.OBSERVATION, value=val)
            ids.append(nid)
        for _ in range(60):
            op = rng.choice(["edge", "set", "mark", "reval", "supersede",
                             "seal", "sweep"])
            a, b = rng.choice(ids), rng.choice(ids)
            h0 = g.canonical_hash()
            refused = False
            try:
                if op == "edge" and a != b:
                    g.add_edge(feeds=a, depends_on=b)
                elif op == "set":
                    g.set_value(a, rng.choice([None, 3.0, [9]]))
                elif op == "mark":
                    g.mark(a, rng.choice(["missing", "stale", "revised"]),
                           "property test")
                elif op == "reval":
                    cur = g.get(a)["value"]
                    g.revalidate(a, "prop", evidence="prop evidence",
                                 evidence_value=cur,
                                 evidence_versions=g._dependency_versions(a))
                elif op == "supersede" and a != b:
                    g.supersede(a, b, "prop supersede")
                elif op == "seal":
                    if g.get(a)["value"] is not None:
                        g.mark_computed(a, "prop seal")
                elif op == "sweep":
                    g.sweep_stale("2027-01-01")
            except (ValueError, RevalidationError, KeyError) as exc:
                refused = True
                # rejected operations must not have mutated anything
                assert g.canonical_hash() == h0, \
                    f"seed={seed} op={op} mutated graph despite refusal: {exc}"
            # invariants hold after every call, refused or not
            g.verify_invariants()
            for n in g.nodes():
                if n["state"] == "valid":
                    assert n["value"] is not None, \
                        f"seed={seed}: VALID with None value: {n['id']}"
        g.assert_acyclic()


def test_refused_revalidate_preserves_hash():
    g = DepGraph()
    g.add_node("root", kind=NodeKind.OBSERVATION, value=None)
    h0 = g.canonical_hash()
    for kwargs in ({"evidence": "junk"},
                   {"evidence": "junk", "evidence_value": None}):
        try:
            g.revalidate("root", "x", **kwargs)
            raise AssertionError("junk revalidation accepted")
        except RevalidationError:
            pass
        assert g.canonical_hash() == h0
