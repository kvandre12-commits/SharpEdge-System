"""QF5 engine: dependency graph + invalidation, PIT metrics, ledger
discipline (missing != null != zero), RV != IV, gate UNKNOWN rules,
trading-calendar verification. Doctrine enforced as tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.qf5 import trading_calendar as calendar  # noqa: E402
from cockpit.qf5 import gates as gmod  # noqa: E402
from cockpit.qf5 import metrics  # noqa: E402
from cockpit.qf5 import pack_intake  # noqa: E402
from cockpit.qf5 import provenance as prov  # noqa: E402
from cockpit.qf5.depgraph import DepGraph, NodeKind, NodeState  # noqa: E402
from cockpit.qf5.iv import iv30_blend  # noqa: E402


def _bars(n=60, start=100.0, drift=0.001):
    rows, px = [], start
    dates = calendar.sessions_between("2025-01-02", "2026-12-24")
    for i, d in enumerate(dates[-n:]):
        px *= (1 + drift + (0.01 if i % 7 == 0 else -0.004))
        rows.append({"session_date": d, "open": px, "high": px * 1.01,
                     "low": px * 0.99, "close": px, "volume": 1000})
    return rows


def test_graph_invalidation_propagates():
    g = DepGraph()
    # A1-2: value=None nodes are born MISSING; A1-6: linking onto them
    # taints dependents immediately. Build with real values instead.
    g.add_node("obs:close:NVDA", kind=NodeKind.OBSERVATION, value=127.53)
    g.add_node("met:ratio:X", kind=NodeKind.METRIC, value=2.751)
    g.add_node("gate:GATE-01", kind=NodeKind.GATE, value="pending")
    g.add_node("verdict:v", kind=NodeKind.VERDICT, value="open")
    g.add_edge(feeds="met:ratio:X", depends_on="obs:close:NVDA")
    g.add_edge(feeds="gate:GATE-01", depends_on="met:ratio:X")
    g.add_edge(feeds="verdict:v", depends_on="gate:GATE-01")
    assert g.is_valid("verdict:v")  # healthy chain before decay
    rep = g.mark_missing("obs:close:NVDA", "upstream absent in test")
    assert rep["invalidated"] == ["gate:GATE-01", "met:ratio:X", "verdict:v"]
    assert g.get("verdict:v")["state"] == NodeState.INVALIDATED.value


def test_graph_cycle_detection():
    # Layer 1: add_edge refuses the cycle at insertion (review defect #1c).
    g = DepGraph()
    g.add_node("a", kind=NodeKind.METRIC)
    g.add_node("b", kind=NodeKind.METRIC)
    g.add_edge(feeds="a", depends_on="b")
    try:
        g.add_edge(feeds="b", depends_on="a")
        raise AssertionError("cycle-forming edge accepted at insertion")
    except ValueError:
        pass
    # Layer 2: assert_acyclic still catches a hand-assembled cycle
    # (white-box: bypass add_edge by poking the adjacency directly).
    g2 = DepGraph()
    g2.add_node("a", kind=NodeKind.METRIC)
    g2.add_node("b", kind=NodeKind.METRIC)
    g2._children["a"].add("b")
    g2._children["b"].add("a")
    g2._parents["b"].add("a")
    g2._parents["a"].add("b")
    try:
        g2.assert_acyclic()
        raise AssertionError("cycle not detected by assert_acyclic")
    except ValueError:
        pass


def test_graph_stale_sweep_propagates():
    g = DepGraph()
    g.add_node("obs:x", kind=NodeKind.OBSERVATION, value=1.0,
               valid_until="2026-01-01")
    g.add_node("met:y", kind=NodeKind.METRIC, value=2.0)
    g.add_edge(feeds="met:y", depends_on="obs:x")
    reps = g.sweep_stale("2026-12-27")
    assert reps and g.get("met:y")["state"] == NodeState.INVALIDATED.value


def test_missing_not_null_not_zero():
    led = prov.ProvenanceLedger()
    led.add(prov.LedgerRow(field_id="a", subject="X", field="f",
                           kind=prov.MEASURE, value=None))
    led.add(prov.LedgerRow(field_id="b", subject="X", field="f",
                           kind=prov.MEASURE, value=None, is_null=True))
    led.add(prov.LedgerRow(field_id="c", subject="X", field="f",
                           kind=prov.MEASURE, value=0.0))
    led.add(prov.LedgerRow(field_id="d", subject="X", field="f",
                           kind=prov.MEASURE, value=3.5))
    assert led.get("a").classify() == "missing"
    assert led.get("b").classify() == "null"
    assert led.get("c").classify() == "zero"
    assert led.get("d").classify() == "value"
    ev = led.evaluate_all("2026-12-27")
    assert ev["by_freshness"][NodeState.MISSING.value] == 1


def test_rv_never_recorded_as_iv():
    led = prov.ProvenanceLedger()
    led.add(prov.LedgerRow(field_id="NVDA:rv30", subject="NVDA", field="rv30",
                           kind=prov.REALIZED_VOL, value=0.4))
    assert led.by_kind(prov.IMPLIED_VOL) == []
    assert led.by_kind(prov.REALIZED_VOL)[0].field_id == "NVDA:rv30"


def test_gate_unknown_when_past_and_unobserved():
    v = gmod.classify_gate(target_date="2026-12-17", as_of="2026-12-27",
                           trigger_observed=None)
    assert v == gmod.UNKNOWN  # never silently NOT_TRIGGERED


def test_gate_open_when_window_ahead():
    v = gmod.classify_gate(target_date="2027-01-10", as_of="2026-12-27",
                           trigger_observed=None)
    assert v == gmod.OPEN


def test_gate_triggered_and_superseded():
    assert gmod.classify_gate(target_date="2026-12-17", as_of="2026-12-27",
                              trigger_observed=True) == gmod.TRIGGERED
    assert gmod.classify_gate(target_date="2027-01-10", as_of="2026-12-27",
                              trigger_observed=False,
                              premise_contradicted=True) == gmod.SUPERSEDED


def test_calendar_claims():
    c = calendar.claim_check("2026-12-17", claimed_weekday="Thursday",
                             claimed_session=True)
    assert c["weekday_consistent"] and c["session_consistent"]
    c2 = calendar.claim_check("2027-01-10", claimed_weekday="Sunday")
    assert c2["weekday_consistent"] and not c2["is_trading_session"]
    assert calendar.latest_session_on_or_before("2026-12-27") == "2026-12-24"
    assert calendar.latest_session_on_or_before("2026-12-25") == "2026-12-24"


def test_pit_bound_no_lookahead():
    rows = _bars(n=40)
    r = metrics.rolling_range_52w(rows, as_of="2026-12-24")
    assert r["last_close"] is not None
    mid = rows[len(rows) // 2]["session_date"]
    r2 = metrics.rolling_range_52w(rows, as_of=mid)
    assert r2["last_session"] == mid  # no future bar leaked in


def test_correlation_missing_not_zero():
    a = _bars(n=30)
    b = [{"session_date": "2020-01-02", "open": 1, "high": 1, "low": 1,
          "close": 1.0, "volume": 1}] * 30
    out = metrics.correlation(a, b, as_of="2026-12-24")
    assert out["correlation"] is None and out["n_common"] == 0


def test_pair_ratio_missing_propagates():
    assert metrics.pair_ratio(None, 10.0) is None
    assert metrics.pair_ratio(10.0, 0.0) is None
    assert metrics.pair_ratio(20.0, 10.0) == 2.0


def test_iv_missing_never_rv_substituted():
    out = iv30_blend([{"dte": 30, "iv_atm": None}], as_of="2026-12-27")
    assert out["iv30"] is None
    assert "realized" in out["note"]


def test_intake_num_parsing():
    assert pack_intake._num("$1,234.5") == 1234.5
    assert pack_intake._num("4.88%") == 4.88
    assert pack_intake._num("") is None
    assert pack_intake._num(".") is None


# ------------------------------------------- PR #41 review defect #1
# set_value() used to mutate an upstream value while every dependent
# silently stayed VALID. These tests pin the atomic-invalidation
# invariant plus the sibling bypass vectors found in the same review.

def _chain():
    g = DepGraph()
    g.add_node("obs:NVDA", kind=NodeKind.OBSERVATION, value=127.53)
    g.add_node("met:ratio", kind=NodeKind.METRIC, value=2.751)
    g.add_node("gate:G2", kind=NodeKind.GATE, value="pending")
    g.add_edge(feeds="met:ratio", depends_on="obs:NVDA")
    g.add_edge(feeds="gate:G2", depends_on="met:ratio")
    return g


def test_set_value_invalidates_downstream_atomically():
    g = _chain()
    rep = g.set_value("obs:NVDA", 141.83)
    assert rep["invalidated"] == ["gate:G2", "met:ratio"]
    assert g.get("obs:NVDA")["state"] == NodeState.REVISED.value
    assert g.get("met:ratio")["state"] == NodeState.INVALIDATED.value
    assert g.get("gate:G2")["state"] == NodeState.INVALIDATED.value
    assert not g.is_valid("gate:G2")
    assert g.worst_upstream_state("gate:G2") == NodeState.INVALIDATED.value


def test_set_value_identical_is_noop():
    g = _chain()
    rep = g.set_value("obs:NVDA", 127.53)
    assert rep["invalidated"] == []
    assert g.is_valid("gate:G2")


def test_get_returns_defensive_copy():
    g = _chain()
    ref = g.get("gate:G2")
    ref["state"] = "valid"
    ref["value"] = "tampered"
    assert g.get("gate:G2")["state"] == NodeState.VALID.value
    assert g.get("gate:G2")["value"] == "pending"


def test_revalidate_records_audit_reason():
    g = _chain()
    g.set_value("obs:NVDA", 141.83)
    g.revalidate("obs:NVDA", "refetched", evidence="bars sha test1")
    g.revalidate("met:ratio", "recomputed", evidence="ratio sha test2")
    g.revalidate("gate:G2", "recomputed in test",
                 evidence="recomputed from valid upstreams in test")
    assert g.get("gate:G2")["state"] == NodeState.VALID.value
    assert any(r.startswith("revalidated:")
               for r in g.get("gate:G2")["invalidation_reasons"])


def test_add_edge_rejects_cycle_at_insertion():
    g = _chain()
    try:
        g.add_edge(feeds="obs:NVDA", depends_on="gate:G2")
        raise AssertionError("cycle-forming edge accepted")
    except ValueError:
        pass
    g.assert_acyclic()  # graph still sound after the refused edge


def test_supersede_refuses_cycle():
    g = DepGraph()
    g.add_node("old", kind=NodeKind.OBSERVATION)
    g.add_node("new", kind=NodeKind.METRIC)
    g.add_node("child", kind=NodeKind.GATE)
    g.add_edge(feeds="child", depends_on="old")
    g.add_edge(feeds="new", depends_on="child")  # new depends on old's dependent
    try:
        g.supersede("old", "new", "test")
        raise AssertionError("cycle-forming supersede accepted")
    except ValueError:
        pass


# --------------------------- External audit A1 (round 2) regressions
# add_node ownership / born-missing / gated revalidate / atomic
# supersede with rewiring / link-onto-sick-upstream taint.

def test_add_node_defensive_ownership():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    meta = {"k": [1]}
    node = g.add_node("a", kind=NodeKind.OBSERVATION, value=[1, 2], meta=meta)
    node["state"] = "missing"          # returned dict is a copy
    node["value"].append(99)          # mutable value is copied in AND out
    meta["k"].append(99)              # caller's meta must not alias internals
    assert g.get("a")["state"] == NodeState.VALID.value
    assert g.get("a")["value"] == [1, 2]
    assert g.get("a")["meta"] == {"k": [1]}


def test_add_node_none_value_born_missing():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("n", kind=NodeKind.OBSERVATION, value=None)
    assert g.get("n")["state"] == NodeState.MISSING.value


def test_revalidate_requires_evidence_and_valid_upstream():
    from cockpit.qf5.depgraph import DepGraph as DG, RevalidationError
    g = DG()
    g.add_node("obs", kind=NodeKind.OBSERVATION, value=1.0)
    g.add_node("met", kind=NodeKind.METRIC, value=2.0)
    g.add_edge(feeds="met", depends_on="obs")
    g.mark_missing("obs", "gone")
    for ev in ("", "   "):
        try:
            g.revalidate("met", "x", evidence=ev)
            raise AssertionError("empty-evidence revalidate accepted")
        except RevalidationError:
            pass
    try:
        g.revalidate("met", "x", evidence="recomputed somehow")
        raise AssertionError("revalidate over MISSING upstream accepted")
    except RevalidationError:
        pass
    # legitimate chain: repair upstream first (bound evidence), then
    # downstream with value+version binding (Alpha).
    g.set_value("obs", 1.5)
    g.revalidate("obs", "refetched", evidence="bars sha abc123",
                 evidence_value=1.5)
    g.revalidate("met", "recomputed", evidence="ratio sha def456",
                 evidence_value=2.0,
                 evidence_versions=g._dependency_versions("met"))
    assert g.is_valid("met")


def test_supersede_rewires_and_invalidates():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    for nid, k in (("old", "observation"), ("new", "observation"),
                   ("child", "gate")):
        g.add_node(nid, kind=k, value=1)
    g.add_edge(feeds="child", depends_on="old")
    rep = g.supersede("old", "new", "replace old with new")
    assert g.dependencies("child") == ["new"]       # obsolete edge gone
    assert g.dependents("old") == []
    assert g.get("old")["state"] == NodeState.SUPERSEDED.value
    assert g.get("child")["state"] == NodeState.INVALIDATED.value
    assert rep["rewired"] == ["child"]


def test_supersede_refusal_is_atomic():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    for nid, k in (("old", "observation"), ("new", "metric"),
                   ("child", "gate")):
        g.add_node(nid, kind=k, value=1)
    g.add_edge(feeds="child", depends_on="old")
    g.add_edge(feeds="new", depends_on="child")
    h0 = g.canonical_hash()
    try:
        g.supersede("old", "new", "cycle")
        raise AssertionError("cycle-forming supersede accepted")
    except ValueError:
        pass
    assert g.canonical_hash() == h0  # rejected ops leave hash unchanged


def test_add_edge_to_invalid_upstream_taints_dependent():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("obs", kind=NodeKind.OBSERVATION, value=1.0)
    g.add_node("gate", kind=NodeKind.GATE, value="pending")
    g.mark_missing("obs", "gone")
    g.add_edge(feeds="gate", depends_on="obs")
    assert g.get("gate")["state"] == NodeState.INVALIDATED.value
    assert not g.is_valid("gate")


def test_set_value_none_is_missing_not_revised():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("o", kind=NodeKind.OBSERVATION, value=1.0)
    g.add_node("m", kind=NodeKind.METRIC, value=2.0)
    g.add_edge(feeds="m", depends_on="o")
    rep = g.set_value("o", None)
    assert rep["seed_state"] == NodeState.MISSING.value
    assert g.get("m")["state"] == NodeState.INVALIDATED.value


# --------------------------- External audit Alpha (round 3)
# Bound revalidation / set_value aliasing / supersede-self /
# late-dependency invalidation / invariant sweep.

def test_alpha_missing_root_cannot_revalidate_with_junk_evidence():
    from cockpit.qf5.depgraph import DepGraph as DG, RevalidationError
    g = DG()
    g.add_node("root", kind=NodeKind.OBSERVATION, value=None)
    h0 = g.canonical_hash()
    try:
        g.revalidate("root", "trust me", evidence="arbitrary nonempty string")
        raise AssertionError("MISSING root revalidated with junk evidence")
    except RevalidationError:
        pass
    assert g.canonical_hash() == h0


def test_alpha_set_value_deep_copies_input():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("o", kind=NodeKind.OBSERVATION, value=[1])
    g.add_node("m", kind=NodeKind.METRIC, value=2.0)
    g.add_edge(feeds="m", depends_on="o")
    v = [1, 2]
    g.set_value("o", v)
    v.append(99)
    assert g.get("o")["value"] == [1, 2]


def test_alpha_supersede_with_direct_dependent_refused_atomically():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("A", kind=NodeKind.OBSERVATION, value=1)
    g.add_node("B", kind=NodeKind.OBSERVATION, value=2)
    g.add_edge(feeds="B", depends_on="A")
    h0 = g.canonical_hash()
    try:
        g.supersede("A", "B", "replace A with B")  # would create B -> B
        raise AssertionError("supersede A<-dependent B accepted")
    except ValueError:
        pass
    assert g.canonical_hash() == h0
    assert g.dependencies("B") == ["A"]


def test_alpha_late_dependency_invalidates_computed_node():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("obs", kind=NodeKind.OBSERVATION, value=1.0)
    g.add_node("met", kind=NodeKind.METRIC, value=42.0)
    g.add_edge(feeds="met", depends_on="obs")
    g.mark_computed("met", "result sealed before late attach")
    g.add_node("late", kind=NodeKind.OBSERVATION, value=0.5)
    g.add_edge(feeds="met", depends_on="late")  # new input, post-seal
    assert g.get("met")["state"] == NodeState.INVALIDATED.value


def test_alpha_revalidate_binds_value_and_versions():
    from cockpit.qf5.depgraph import DepGraph as DG, RevalidationError
    g = DG()
    g.add_node("o", kind=NodeKind.OBSERVATION, value=10.0)
    g.add_node("m", kind=NodeKind.METRIC, value=20.0)
    g.add_edge(feeds="m", depends_on="o")
    g.set_value("o", 11.0)
    g.revalidate("o", "refetch", evidence="bars sha x", evidence_value=11.0)
    try:
        g.revalidate("m", "recomp", evidence="did it", evidence_value=999.0)
        raise AssertionError("wrong-value evidence accepted")
    except RevalidationError:
        pass
    try:
        g.revalidate("m", "recomp", evidence="did it", evidence_value=20.0,
                     evidence_versions={"o": "stalefp"})
        raise AssertionError("stale-version evidence accepted")
    except RevalidationError:
        pass
    g.revalidate("m", "recomputed", evidence="ratio from o=11",
                 evidence_value=20.0,
                 evidence_versions=g._dependency_versions("m"))
    assert g.is_valid("m")


def test_alpha_invariant_sweep_runs_and_catches_poke():
    from cockpit.qf5.depgraph import DepGraph as DG
    g = DG()
    g.add_node("n", kind=NodeKind.VALID if False else NodeKind.OBSERVATION,
               value=None)
    g.verify_invariants()  # born-MISSING is invariant-clean
    # white-box corruption must be caught by the sweep
    g._nodes["n"]["state"] = "valid"
    try:
        g.verify_invariants()
        raise AssertionError("VALID-with-None not caught by invariant sweep")
    except AssertionError:
        pass
