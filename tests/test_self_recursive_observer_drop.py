from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from scripts.agents import self_recursive_observer_drop as observer


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SelfRecursiveObserverDropTests(unittest.TestCase):
    def _seed(self, outputs: Path, *, trade_allowed: bool = False) -> dict[str, Path]:
        outputs.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        created = now.isoformat()
        paths = {
            "workflow_state": outputs / "workflow_state.json",
            "execution_plan": outputs / "execution_plan.json",
            "approval_decision": outputs / "approval_decision.json",
            "journal": outputs / "journal.json",
            "brief": outputs / "operator_brief.json",
            "contract": outputs / "agent_v1_decision.json",
            "dashboard": outputs / "morning_open_dashboard.json",
            "session_review": outputs / "operator_session_review.json",
            "beta": outputs / "robinhood_beta_execution.json",
        }

        stale = (
            []
            if trade_allowed
            else [
                {
                    "input": "signal",
                    "date": "2026-09-18",
                    "age_days": 97,
                    "max_age_days": 3,
                    "status": "stale",
                    "reason": "age_exceeds_threshold",
                    "source_ref": "data/spy_truth.db:signals_daily",
                }
            ]
        )
        blockers = [] if trade_allowed else ["controller_hold", "stale_or_missing_inputs"]
        common = {
            "schema_version": "agent_language.v1",
            "created_ts": created,
            "run_id": "run-123",
            "agent_id": "test-agent",
            "symbol": "SPY",
        }
        _write_json(
            paths["workflow_state"],
            {
                **common,
                "object_name": "workflow_state",
                "authority": "informational",
                "state": {
                    "lifecycle_stage": "blocked",
                    "operator_action": "stand_down",
                    "readiness": "blocked",
                    "broker_integration_status": "unbound",
                    "monitoring_mode": "artifact_only_manual_review",
                },
                "market_context": {},
                "historical_context": {"available": False},
                "blockers": blockers,
                "risk_flags": [],
                "freshness": {"stale_inputs": stale},
            },
        )
        _write_json(
            paths["approval_decision"],
            {
                **common,
                "object_name": "approval_decision",
                "authority": "authoritative_permission_gate",
                "decision": "operator_confirm_required" if trade_allowed else "hold",
                "trade_allowed": trade_allowed,
                "broker_order_allowed": False,
                "required_human_action": "confirm_order" if trade_allowed else "none",
                "permissions": {
                    "read_market_data": True,
                    "place_order": False,
                    "monitor_quotes": False,
                },
                "blocking_reasons": blockers,
                "risk_flags": [],
                "risk_limits": {"max_capital_risk_pct": 0.25 if trade_allowed else 0.0, "risk_state": "PROBE"},
                "confidence": {
                    "evidence_quality": 0.9,
                    "trade_edge_confidence": 0.72 if trade_allowed else 0.0,
                },
                "freshness": {"stale_inputs": stale, "evaluated_at": created},
            },
        )

        from scripts.agents.writer_authority import sign_authority_payload as _sign3
        _ap3 = json.loads(paths["approval_decision"].read_text(encoding="utf-8"))
        _ap3["authority_mac"] = _sign3(_ap3); _ap3["authority_mac_alg"] = "hmac-sha256-cooperative-v1"
        _write_json(paths["approval_decision"], _ap3)
        _write_json(
            paths["execution_plan"],
            {
                **common,
                "object_name": "execution_plan",
                "authority": "advisory",
                "plan_status": "approval_pending_operator" if trade_allowed else "blocked",
                "objective": "Review observer packet.",
                "intended_action": "review_trade_plan" if trade_allowed else "stand_down",
                "steps": ["Review packet."],
                "prerequisites": {"blocking_reasons": blockers, "stale_inputs": stale, "required_approvals": []},
                "reference_context": {},
            },
        )
        _write_json(
            paths["journal"],
            {
                **common,
                "object_name": "journal",
                "authority": "historical_non_authoritative",
                "entries_total": 0,
                "entries_reviewed": 0,
                "latest_entry": {},
                "recurring_patterns": {"top_blockers": []},
                "lessons": [],
            },
        )
        _write_json(
            paths["brief"],
            {
                "created_ts": created,
                "symbol": "SPY",
                "operator_action": "review_trade_plan" if trade_allowed else "stand_down",
                "headline": "Observer test headline.",
                "focus": {},
                "next_steps": ["Review packet."],
                "summary": {"broker_integration_status": "unbound"},
            },
        )
        _write_json(
            paths["contract"],
            {
                "created_ts": created,
                "symbol": "SPY",
                "decision": "operator_confirm_required" if trade_allowed else "hold",
                "trade_allowed": trade_allowed,
                "broker_order_allowed": False,
                "required_human_action": "confirm_order" if trade_allowed else "none",
                "permissions": {"read_market_data": True, "place_order": False},
                "blocking_reasons": blockers,
                "risk_flags": [],
                "freshness": {"stale_inputs": stale, "evaluated_at": created},
                "confidence_evidence_quality": 0.9,
                "confidence_trade_edge": 0.72 if trade_allowed else 0.0,
                "risk_state": "PROBE",
                "max_capital_risk_pct": 0.25 if trade_allowed else 0.0,
                "broker_integration_status": "unbound",
                "monitoring_mode": "artifact_only_manual_review",
            },
        )
        _write_json(
            paths["dashboard"],
            {
                "schema_version": "morning_open_dashboard.v1",
                "created_ts": created,
                "readiness": "review" if trade_allowed else "blocked",
                "operator_action": "review_trade_plan" if trade_allowed else "stand_down",
            },
        )
        _write_json(paths["session_review"], {"journal_entries_reviewed": 0, "latest_entry": {}, "top_blockers": []})
        _write_json(paths["beta"], {"required_approvals": []})
        _entries = []
        for _nm in ["approval_decision.json", "workflow_state.json", "execution_plan.json", "journal.json"]:
            _p = outputs / _nm
            if _p.exists():
                _entries.append({"path": f"outputs/{_nm}", "sha256": __import__("hashlib").sha256(_p.read_bytes()).hexdigest(), "bytes": _p.stat().st_size})
        (outputs / "generation_manifest.json").write_text(json.dumps(
            {"schema": "sharpedge.generation_manifest.v1", "generated_at": created,
             "complete": True, "entries": _entries}), encoding="utf-8")
        return paths

    def _patched(self, outputs: Path):
        return patch.multiple(
            observer,
            OUTDIR=outputs,
            WORKFLOW_STATE_JSON=outputs / "workflow_state.json",
            EXECUTION_PLAN_JSON=outputs / "execution_plan.json",
            APPROVAL_DECISION_JSON=outputs / "approval_decision.json",
            JOURNAL_JSON=outputs / "journal.json",
            BRIEF_JSON=outputs / "operator_brief.json",
            CONTRACT_JSON=outputs / "agent_v1_decision.json",
            SESSION_REVIEW_JSON=outputs / "operator_session_review.json",
            BETA_JSON=outputs / "robinhood_beta_execution.json",
            DASHBOARD_JSON=outputs / "morning_open_dashboard.json",
            OUT_JSON=outputs / "observer_drop.json",
            OUT_TXT=outputs / "observer_drop.txt",
        )

    def test_blocked_station_produces_non_authoritative_pickup_packet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            paths = self._seed(outputs, trade_allowed=False)
            before = {key: _hash(path) for key, path in paths.items() if path.exists()}
            from scripts.agents import settlement as _settlement
            with self._patched(outputs), patch.object(_settlement, "REPO_ROOT", Path(tmp)), patch.object(_settlement, "RECEIPTS_PATH", outputs / "settlement_receipts.jsonl"):
                drop = observer.build_observer_drop()
                text = observer.render_text(drop)
                observer.main()
            after = {key: _hash(path) for key, path in paths.items() if path.exists()}

        self.assertEqual(drop["authority"], "recommendation_only_non_authoritative")
        self.assertFalse(drop["trade_allowed"])
        self.assertFalse(drop["broker_order_allowed"])
        self.assertEqual(drop["evidence_grades"]["durable_evidence"], "insufficient")
        self.assertEqual(drop["pickup_packet"]["for_actor"], "Kurtis")
        self.assertTrue(drop["pickup_packet"]["recommended_actions_for_kurtis"])
        self.assertTrue(all(item["sandbox"] for item in drop["candidate_forks"]))
        self.assertTrue(all(not item["promotion_eligible"] for item in drop["candidate_forks"]))
        self.assertIn("RECOMMENDATION ONLY — NOT AUTHORITY", text)
        self.assertEqual(before, after)

    def test_candidate_forks_never_upgrade_permission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            self._seed(outputs, trade_allowed=True)
            with self._patched(outputs):
                drop = observer.build_observer_drop()

        self.assertTrue(drop["pickup_packet"]["approval_decision_echo"]["trade_allowed"])
        self.assertFalse(drop["trade_allowed"])
        self.assertTrue(all(item["permission_effect"] == "none" for item in drop["candidate_forks"]))

    def test_missing_inputs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            outputs.mkdir(parents=True)
            with self._patched(outputs):
                drop = observer.build_observer_drop()

        self.assertEqual(drop["evidence_grades"]["durable_evidence"], "insufficient")
        self.assertEqual(drop["pickup_packet"]["approval_decision_echo"]["decision"], "blocked")
        self.assertFalse(drop["trade_allowed"])

    def test_expired_approval_is_blocked_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            paths = self._seed(outputs, trade_allowed=True)
            approval = json.loads(paths["approval_decision"].read_text(encoding="utf-8"))
            approval["created_ts"] = (datetime.now(UTC) - timedelta(days=2)).isoformat()
            _write_json(paths["approval_decision"], approval)
            with self._patched(outputs):
                drop = observer.build_observer_drop()

        codes = {item["code"] for item in drop["promotion_audit"]["findings"]}
        self.assertTrue({"approval_expired_for_observer", "approval_timestamp_missing"} & codes)
        self.assertEqual(drop["promotion_audit"]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
