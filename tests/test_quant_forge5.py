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
    g.add_node("obs:close:NVDA", kind=NodeKind.OBSERVATION)
    g.add_node("met:ratio:X", kind=NodeKind.METRIC)
    g.add_node("gate:GATE-01", kind=NodeKind.GATE)
    g.add_node("verdict:v", kind=NodeKind.VERDICT)
    g.add_edge(feeds="met:ratio:X", depends_on="obs:close:NVDA")
    g.add_edge(feeds="gate:GATE-01", depends_on="met:ratio:X")
    g.add_edge(feeds="verdict:v", depends_on="gate:GATE-01")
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
    g.add_node("obs:x", kind=NodeKind.OBSERVATION, valid_until="2026-01-01")
    g.add_node("met:y", kind=NodeKind.METRIC)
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
    g.revalidate("gate:G2", "recomputed in test")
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
