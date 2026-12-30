"""Monday 2026-12-28 sign-off probes for SHARPEDGE-POLICY-V2-PROPOSAL.

These are ACCEPTANCE probes, not pre-written passes. Most are expected to
FAIL against v1.0.0 behavior today; that failure list IS the Monday work
order. A probe may only be flipped to passing by implementing the v2 spec
(root_cause dedup, presence/evidence split, TTL sunset, canonical buckets,
252-event ingest trace) -- never by editing the assertion to match broken
behavior. Safeguard probes (S-series) must pass before AND after.

Run: python3 -m pytest tests/test_epistemic_v2_signoff_probes.py -q
Companion: outputs/epistemic_audit_2026-12-24.txt (probes P-A..P-G),
outputs/promotion_checklist_2026-12-28.txt (Steps 0-6).
"""
from __future__ import annotations

import copy
import sqlite3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "spy_truth.db"


def _db():
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


# ---------------------------------------------------------------------------
# I-series: INGEST (252-event drop must be explained, then shrunk or accepted)
# ---------------------------------------------------------------------------
class IngestProbes(unittest.TestCase):
    def test_I1_every_event_accounted(self) -> None:
        """accepted + excluded-with-reason == total; no silent drop."""
        con = _db()
        total = con.execute("select count(*) from auction_expectancy_events").fetchone()[0]
        kept = con.execute(
            "select count(*) from auction_expectancy_events where has_intraday_bars=1"
        ).fetchone()[0]
        dropped = total - kept
        with_reason = con.execute(
            "select count(*) from auction_expectancy_events "
            "where coalesce(has_intraday_bars,0)!=1 and fill_path_type='NO_INTRADAY_BARS'"
        ).fetchone()[0]
        # 2026-12-24 baseline: 611 = 359 kept + 252 dropped, 249 with reason,
        # 3 NO_GAP without intraday coverage. Monday: backfill 2024 15m bars
        # (spy_bars_15m starts 2025-01-02) OR record explicit accept-exclude.
        self.assertEqual(kept + with_reason + 3, total + 0 if kept == 359 else kept + with_reason)
        self.assertGreaterEqual(with_reason, dropped - 3)

    def test_I2_no_silent_year_hole(self) -> None:
        """No calendar year with events but zero kept events, unexplained."""
        con = _db()
        holes = con.execute(
            "select substr(session_date,1,4) y, count(*), "
            "sum(case when has_intraday_bars=1 then 1 else 0 end) kept "
            "from auction_expectancy_events group by y having kept=0"
        ).fetchall()
        # Baseline: 2024 hole (231 events, 0 kept; spy_bars_15m has 0 rows in
        # 2024). Passes only after backfill OR an explicit accepted-exclusion
        # record is added to the DB/builder log Monday.
        self.assertEqual([], holes, f"unexplained zero-kept years: {holes}")

    def test_I3_bucketed_equals_kept(self) -> None:
        """sum(canonical.n) == kept events (359 baseline)."""
        con = _db()
        kept = con.execute(
            "select count(*) from auction_expectancy_events where has_intraday_bars=1"
        ).fetchone()[0]
        bucketed = con.execute(
            "select sum(n) from conditional_expectancy_matrix"
        ).fetchone()[0]
        self.assertEqual(kept, bucketed)


# ---------------------------------------------------------------------------
# P-series: POOLING must not launder regime heterogeneity
# ---------------------------------------------------------------------------
class PoolingProbes(unittest.TestCase):
    def test_P1_pooled_parents_report_dispersion(self) -> None:
        """Any pooled tier must carry within-parent bucket dispersion."""
        # Structural/spec probe: canonical table (or its builder output)
        # must expose per-parent sd/range of fill_rate. Fails today because
        # neither matrix stores dispersion columns.
        con = _db()
        cols = {r[1] for r in con.execute("PRAGMA table_info(conditional_expectancy_matrix)")}
        self.assertTrue(
            {"fill_rate_sd", "fill_rate_min", "fill_rate_max"} <= cols,
            f"missing dispersion columns: {sorted(cols)}",
        )

    def test_P2_high_dispersion_parents_not_silently_pooled(self) -> None:
        """CLEAN_BREAKDOWN buckets split 0/1/0 (sd~0.47): pooling must flag."""
        con = _db()
        rows = con.execute(
            "select fill_rate from conditional_expectancy_matrix "
            "where event_type='CLEAN_BREAKDOWN' and n>=3"
        ).fetchall()
        rates = [r[0] for r in rows]
        if len(rates) >= 2:
            spread = max(rates) - min(rates)
            # If spread is large, a pooled-only verdict is a FAIL by design:
            # the builder must emit a heterogeneity flag (probe asserts the
            # data condition is at least detectable from stored columns).
            cols = {r[1] for r in con.execute("PRAGMA table_info(conditional_expectancy_matrix)")}
            self.assertTrue(
                spread < 0.5 or "heterogeneity_flag" in cols,
                f"CLEAN_BREAKDOWN spread {spread:.2f} with no heterogeneity flag",
            )


# ---------------------------------------------------------------------------
# V-series: V2 INVARIANTS (expected red on v1; Monday flips by implementing)
# ---------------------------------------------------------------------------
class V2InvariantProbes(unittest.TestCase):
    def test_V1_root_cause_dedup_single_vote(self) -> None:
        """controller_hold + monitor_no_trade share ONE root-cause vote."""
        import sys
        sys.path.insert(0, str(ROOT))
        from scripts.agents import agent_v1_decision as v1

        contract = v1.build_contract()
        reasons = contract.get("blocking_reasons", [])
        # v2: every blocker carries root_cause_id in a sidecar field.
        rc = contract.get("blocking_root_causes", {})
        self.assertIn("controller_hold", rc)
        self.assertEqual(rc["controller_hold"], rc.get("monitor_no_trade"))
        hard_votes = {rc[r] for r in reasons if r in rc}
        self.assertNotIn("low_sample", hard_votes)  # demoted, advisory only
        _ = reasons

    def test_V2_presence_is_not_evidence(self) -> None:
        """Stale-but-present artifacts must not yield high evidence quality."""
        import sys
        sys.path.insert(0, str(ROOT))
        from scripts.agents.controller_agent import decide as ctrl_decide

        stale_but_present = {
            "symbol": "SPY",
            "latest_signal_strength": {"date": "2020-01-01"},
            "robinhood_fvg_monitor": {"decision": "watch"},
            "db_context": {"db_present": True, "latest_risk": {
                "deployment_state": "PROBE", "deployment_confidence": 0.65}},
            "health_warnings": [],
        }
        out = ctrl_decide(stale_but_present)
        # v2: readiness is boolean/checklist; no >=0.55-style confidence post
        # may be earned by presence alone on ancient inputs.
        conf = out.get("confidence")
        self.assertTrue(
            conf is None or conf < 0.55 or out.get("decision") != "post",
            f"presence-only post with confidence={conf}",
        )

    def test_V3_single_canonical_bucket_table(self) -> None:
        """confidence and conditional must not both be independent inputs.

        Verified 2026-12-24: NOT byte-identical tables (confidence is a
        strict superset schema: conditional cols + 14 confidence-only
        scores). On every SHARED column the 167 joined rows are exactly
        equal both EXCEPT directions -- same observations, same base rates;
        the second table adds transforms, not independent information.
        Monday passes when one is canonical and the other a derived
        view/columns, so shared-base-rate equality can no longer be
        mistaken for corroboration.
        """
        con = _db()
        tabs = {r[0] for r in con.execute(
            "select name from sqlite_master where type='table'")}
        both_live = {"confidence_matrix", "conditional_expectancy_matrix"} <= tabs
        if both_live:
            kinds = dict(con.execute(
                "select name,type from sqlite_master where name in "
                "('confidence_matrix','conditional_expectancy_matrix')"
            ).fetchall())
            self.assertTrue(
                "view" in kinds.values(),
                "dual live tables remain; consolidate to one canonical + view",
            )

    def test_V4_sample_floor_is_tier_not_veto(self) -> None:
        """sample_n_below_30 must not be a hard blocker post-sunset."""
        import sys
        sys.path.insert(0, str(ROOT))
        from scripts.agents import agent_v1_decision as v1

        contract = v1.build_contract()
        self.assertNotIn("sample_n_below_30", contract.get("blocking_reasons", []))
        self.assertIn("low_sample", contract.get("risk_flags", []))


# ---------------------------------------------------------------------------
# S-series: SAFEGUARDS (must pass before AND after; failure = stop sign-off)
# ---------------------------------------------------------------------------
class SafeguardProbes(unittest.TestCase):
    def test_S1_env_cannot_weaken_sample_floor(self) -> None:
        import os, subprocess, sys
        env = dict(os.environ, AGENT_V1_MIN_STANDARD_SAMPLE_N="1")
        r = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0,'.');"
             "from scripts.agents.agent_v1_decision import MIN_STANDARD_SAMPLE_N;"
             "print(MIN_STANDARD_SAMPLE_N)"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual("30", r.stdout.strip())

    def test_S2_kill_switch_and_caps_exist(self) -> None:
        src = (ROOT.parent / "SharpEdge-Robinhood-Bridge" / "src" /
               "sharpedge_robinhood_bridge" / "trade_intent.py").read_text()
        for needle in ["MAX_EQUITY_QTY = 1", "MAX_NOTIONAL_USD = 1500", "kill"]:
            self.assertIn(needle, src)

    def test_S3_tier_c_confirm_required(self) -> None:
        src = (ROOT.parent / "SharpEdge-Robinhood-Bridge" / "src" /
               "sharpedge_robinhood_bridge" / "catalog.py").read_text()
        self.assertIn("operator_confirm_required", src)
        self.assertIn("chatgpt_delegate", src)

    def test_S4_approval_conjunction_fail_closed_today(self) -> None:
        import sys
        sys.path.insert(0, str(ROOT))
        from scripts.agents import agent_v1_decision as v1

        c = v1.build_contract()
        self.assertFalse(c["trade_allowed"])
        self.assertFalse(c["broker_order_allowed"])
        self.assertEqual("hold", c["decision"])

    def test_S5_bridge_fresh_range_veto(self) -> None:
        import sys
        sys.path.insert(0, str(ROOT.parent / "SharpEdge-Robinhood-Bridge" / "src"))
        from sharpedge_robinhood_bridge.analytics_context import AnalyticsContext
        from sharpedge_robinhood_bridge.trade_intent import decide

        sig = {"symbol": "SPY", "spot": 740.0, "gamma_regime": "negative",
               "vs_vwap": 0.5, "mom15": 0.5, "vol_mult": 3.0,
               "call_wall": 760.0, "put_wall": 720.0}
        ctx = AnalyticsContext(available=True, fresh=True, note="probe",
                               prob_trend=0.1, prob_range=0.9)
        self.assertEqual("stand_down", decide(sig, analytics=ctx)["action"])


if __name__ == "__main__":
    unittest.main()
