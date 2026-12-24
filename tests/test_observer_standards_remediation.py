from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cockpit"))

from scripts.agents import agent_v1_decision as agent
from scripts.agents import morning_open_dashboard as dashboard
from scripts.agents import robinhood_beta_execution as beta
from scripts.agents.agent_language_views import (
    read_json_status,
    resolve_approval_decision,
)
import bucket_conditioned_spine as spine
import confluence_zones as confluence


class ObserverStandardsRemediationTests(unittest.TestCase):
    def test_corrupt_approval_never_reconstructs_trade_permission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "approval.json"
            bad.write_text("{not json", encoding="utf-8")
            contract = root / "contract.json"
            contract.write_text(
                json.dumps(
                    {
                        "decision": "operator_confirm_required",
                        "trade_allowed": True,
                        "broker_order_allowed": False,
                        "permissions": {"place_order": False},
                        "risk_limits": {"max_capital_risk_pct": 0.25},
                        "blocking_reasons": [],
                    }
                ),
                encoding="utf-8",
            )
            resolved = resolve_approval_decision(bad, contract)

        self.assertFalse(resolved["trade_allowed"])
        self.assertFalse(resolved["broker_order_allowed"])
        self.assertIn("invalid_generation", str(resolved.get("resolution_source")))
        self.assertIn("approval_corrupt", resolved.get("blocking_reasons", []))

    def test_read_json_status_distinguishes_missing_corrupt_and_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = read_json_status(root / "missing.json")
            corrupt_path = root / "corrupt.json"
            corrupt_path.write_text("{bad", encoding="utf-8")
            corrupt = read_json_status(corrupt_path)
            ok_path = root / "ok.json"
            ok_path.write_text(json.dumps({"x": 1}), encoding="utf-8")
            ok = read_json_status(ok_path)

        self.assertEqual(missing["status"], "missing")
        self.assertEqual(corrupt["status"], "corrupt")
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["payload"], {"x": 1})

    def test_future_dated_inputs_are_blocked_not_current(self) -> None:
        monitor = {"latest_gap_event": {"session_date": "2999-01-01"}}
        context = {
            "risk": {"date": "2999-01-01"},
            "signal": {"date": "2999-01-01"},
            "regime": {"date": "2999-01-01"},
            "options": {"session_date": "2999-01-01"},
        }
        rows = agent.input_freshness(monitor, context)
        self.assertTrue(all(row["status"] == "future_dated" for row in rows))
        self.assertTrue(all(row["reason"] == "future_dated_input" for row in rows))

    def test_env_cannot_weaken_sample_or_freshness_gates_below_floors(self) -> None:
        self.assertGreaterEqual(agent.MIN_STANDARD_SAMPLE_N, 30)
        self.assertLessEqual(agent.MAX_CURRENT_AGE_DAYS, 3)
        self.assertLessEqual(agent.MAX_OPTIONS_AGE_DAYS, 7)

    def test_missing_bridge_is_unavailable_not_available(self) -> None:
        self.assertFalse(agent.monitor_bridge_status({})["available"])
        self.assertFalse(beta.monitor_bridge_status({}).get("available", False))

    def test_beta_read_capabilities_require_approval_permission(self) -> None:
        payload = beta.build_payload()
        caps = payload["beta_capabilities"]
        approval = json.loads(Path("outputs/approval_decision.json").read_text(encoding="utf-8"))
        perms = approval.get("permissions", {})
        for key in ["read_account_status", "read_positions", "read_option_chain", "monitor_quotes"]:
            if not perms.get(key):
                self.assertFalse(caps[key], key)

    def test_atomic_write_helpers_exist_and_preserve_content(self) -> None:
        from scripts.agents.agent_language_views import atomic_write_text

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "artifact.json"
            atomic_write_text(path, "hello\n")
            self.assertEqual(path.read_text(encoding="utf-8"), "hello\n")

    def test_dashboard_carries_authority_and_generation_binding(self) -> None:
        payload = dashboard.build_dashboard()
        self.assertEqual(payload["authority"], "informational")
        self.assertIn("generation_binding", payload)
        binding = payload["generation_binding"]
        self.assertTrue(binding["approval_sha256"])
        self.assertEqual(binding["approval_run_id"], payload["generation_binding"]["approval_run_id"])

    def test_expired_approval_blocks_dashboard_readiness(self) -> None:
        approval = {
            "trade_allowed": True,
            "blocking_reasons": [],
            "permissions": {"monitor_quotes": True},
            "created_ts": (datetime.now(UTC) - timedelta(days=2)).isoformat(),
            "freshness": {},
        }
        readiness = dashboard.resolve_dashboard_readiness("review", approval, [])
        self.assertEqual(readiness, "blocked")

    def test_realtime_adjustment_consumers_reject_expired_overlays(self) -> None:
        old = {
            "authority": "diagnostic_shadow_overlay",
            "enabled": True,
            "generated_at": (datetime.now(UTC) - timedelta(days=2)).isoformat(),
            "max_abs_weight_delta": 0.03,
            "adjustments": {"pressure_score": {"weight_delta": 0.03}},
        }
        with patch.dict(os.environ, {spine.REALTIME_ADJUST_ENV: "1"}):
            applied_profile, applied = spine._apply_realtime_adjustments(
                {"pressure_score": 0.10}, old
            )
        self.assertEqual(applied_profile["pressure_score"], 0.10)
        self.assertEqual(applied, [])

        old_conf = {
            "schema": confluence._ADJUSTMENT_SCHEMA,
            "authority": confluence._SHADOW_AUTHORITY,
            "enabled": True,
            "generated_at": (datetime.now(UTC) - timedelta(days=2)).isoformat(),
            "multiplier_bounds": [0.7, 1.3],
            "adjustments": {"wall": {"multiplier": 1.3}},
        }
        points = [{"kind": "wall", "name": "put_wall", "weight": 1.0}]
        with patch.dict(os.environ, {confluence.REALTIME_ADJUST_ENV: "1"}):
            out, applied2 = confluence._apply_weight_overlay(points, old_conf)
        self.assertEqual(out[0]["weight"], 1.0)
        self.assertEqual(applied2, [])

    def test_governance_policy_is_hash_pinned_and_bound(self) -> None:
        from scripts.agents.governance_policy import policy_binding, policy_sha256

        binding = policy_binding()
        self.assertEqual(binding["policy_version"], "1.0.0")
        self.assertEqual(binding["policy_sha256"], policy_sha256())
        self.assertTrue(str(binding["policy_sha256"]).startswith("d56579e6") or len(str(binding["policy_sha256"])) == 64)

    def test_contract_carries_governance_policy_binding(self) -> None:
        contract = agent.build_contract()
        self.assertIn("governance_policy", contract)
        self.assertEqual(contract["governance_policy"]["policy_version"], "1.0.0")

    def test_connector_audit_carries_zero_support_weight(self) -> None:
        from scripts.agents.operator_brief import summarize_latest_execution_audit

        summary = summarize_latest_execution_audit(
            {
                "schema": "sharpedge.robinhood_connector_audit.v1",
                "created_at": "2026-12-24T00:00:00+00:00",
                "requested_action": {"task_type": "x", "symbol": "SPY"},
                "connector_observation": {"connector_status": "filled", "fill_status": "filled", "broker_order_id": "fake-1"},
                "operator_follow_up": {"prompts": []},
            }
        )
        self.assertEqual(summary["evidence_grade"], "SINGLE")
        self.assertEqual(summary["support_weight"], 0)


    def test_generation_manifest_verifies_and_detects_tamper(self) -> None:
        from scripts.agents import agent_language_objects as lang
        from scripts.agents.agent_language_views import verify_generation_manifest

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            outputs.mkdir(parents=True)
            a = outputs / "a.json"; b = outputs / "b.json"
            a.write_text(json.dumps({"x": 1}), encoding="utf-8")
            b.write_text(json.dumps({"y": 2}), encoding="utf-8")
            from scripts.agents import settlement as _settlement
            with patch.object(lang, "OUTDIR", outputs), patch.object(_settlement, "REPO_ROOT", Path(tmp)), patch.object(_settlement, "RECEIPTS_PATH", outputs / "settlement_receipts.jsonl"):
                manifest = lang.write_generation_manifest([a, b])
            ok = verify_generation_manifest(manifest)
            self.assertTrue(ok["valid"], ok["problems"])
            a.write_text(json.dumps({"x": 999}), encoding="utf-8")
            bad = verify_generation_manifest(manifest)
            self.assertFalse(bad["valid"])
            self.assertTrue(any("hash_mismatch" in x for x in bad["problems"]))


    def test_writer_boundary_classifies_and_token_verifies(self) -> None:
        from scripts.agents.writer_authority import WriterAuthority, classify_write

        root = Path.cwd()
        self.assertEqual(classify_write(root / "outputs/approval_decision.json", root), "canonical")
        self.assertEqual(classify_write(root / "outputs/observer_drop.json", root), "observer")
        self.assertEqual(classify_write(root / "outputs/evil.json", root), "forbidden")
        auth = WriterAuthority()
        content = b'{"x": 1}'
        token = auth.issue("outputs/approval_decision.json", content)
        self.assertTrue(auth.verify("outputs/approval_decision.json", content, token))
        self.assertFalse(auth.verify("outputs/approval_decision.json", content, token))  # replay
        token2 = auth.issue("outputs/approval_decision.json", content)
        self.assertFalse(auth.verify("outputs/approval_decision.json", b'{"x": 2}', token2))  # tamper

    def test_overlay_without_policy_hash_is_rejected(self) -> None:
        profile = {"pressure_score": 0.10}
        overlay = {
            "authority": "diagnostic_shadow_overlay",
            "enabled": True,
            "generated_at": datetime.now(UTC).isoformat(),
            "max_abs_weight_delta": 0.03,
            "adjustments": {"pressure_score": {"weight_delta": 0.03}},
        }
        with patch.dict(os.environ, {spine.REALTIME_ADJUST_ENV: "1"}):
            out, applied = spine._apply_realtime_adjustments(profile, overlay)
        self.assertEqual(out["pressure_score"], 0.10)
        self.assertEqual(applied, [])


    def test_expired_approval_blocks_beta_draft(self) -> None:
        # Build payload against a seeded temp outputs tree with expired approval.
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"; outputs.mkdir(parents=True)
            old_ts = (datetime.now(UTC) - timedelta(days=2)).isoformat()
            (outputs / "agent_v1_decision.json").write_text(json.dumps(
                {"symbol": "SPY", "decision": "operator_confirm_required", "trade_allowed": True,
                 "broker_order_allowed": False, "required_human_action": "confirm_order",
                 "permissions": {"read_account_status": True, "read_positions": True,
                                 "read_option_chain": True, "monitor_quotes": True, "place_order": False},
                 "risk_limits": {"max_capital_risk_pct": 0.2, "risk_state": "PROBE"},
                 "blocking_reasons": [], "risk_flags": [], "freshness": {}, "created_ts": old_ts}), encoding="utf-8")
            (outputs / "approval_decision.json").write_text(json.dumps(
                {"symbol": "SPY", "decision": "operator_confirm_required", "trade_allowed": True,
                 "broker_order_allowed": False, "required_human_action": "confirm_order",
                 "permissions": {"read_account_status": True, "read_positions": True,
                                 "read_option_chain": True, "monitor_quotes": True, "place_order": False},
                 "risk_limits": {"max_capital_risk_pct": 0.2, "risk_state": "PROBE"},
                 "blocking_reasons": [], "risk_flags": [], "freshness": {}, "created_ts": old_ts}), encoding="utf-8")
            (outputs / "robinhood_fvg_monitor.json").write_text(json.dumps(
                {"options_context": {"dte_min": 0, "dte_max": 1},
                 "robinhood_mcp_handoff": {"bridge_status": {"available": True, "status": "ready", "fallback_mode": "mcp_quote_monitoring"}}}), encoding="utf-8")
            (outputs / "signal.json").write_text(json.dumps({"edge_token_position": {
                "suggested_action": "enter_put", "recommended_actions": ["enter_put"], "position_state": "flat",
                "contracts_held": 0,
                "current_token": {"event_type": "FAILED BREAKOUT", "side": "PUTS", "status": "confirmed", "level_name": "ORH", "level_price": 502.0}}}), encoding="utf-8")
            (outputs / "operator_brief.json").write_text(json.dumps(
                {"symbol": "SPY", "headline": "x", "operator_action": "review_trade_plan",
                 "focus": {"option_side_watch": "puts_or_put_spreads", "spot": 501.0, "atm_strike": 501.0, "gap_fill_level": "500"}}), encoding="utf-8")
            (outputs / "morning_open_dashboard.json").write_text(json.dumps({"readiness": "review"}), encoding="utf-8")
            with patch.multiple(beta, OUTDIR=outputs, MONITOR_JSON=outputs/"robinhood_fvg_monitor.json",
                                CONTRACT_JSON=outputs/"agent_v1_decision.json", BRIEF_JSON=outputs/"operator_brief.json",
                                DASHBOARD_JSON=outputs/"morning_open_dashboard.json", SIGNAL_JSON=outputs/"signal.json",
                                WORKFLOW_STATE_JSON=outputs/"workflow_state.json", EXECUTION_PLAN_JSON=outputs/"execution_plan.json",
                                APPROVAL_DECISION_JSON=outputs/"approval_decision.json",
                                BETA_JSON=outputs/"beta_src.json", OUT_JSON=outputs/"beta.json", OUT_TXT=outputs/"beta.txt"):
                payload = beta.build_payload()
            self.assertTrue(payload["approval_expired"])
            self.assertFalse(payload["beta_capabilities"]["create_order_draft"])

    def test_expired_approval_blocks_decision_card(self) -> None:
        from scripts.agents.operator_decision_card import build_card
        now = datetime.now(UTC)
        signal = {"ts": now.isoformat(), "spot": 101.0, "vwap": 100.0, "ema9": 100.5, "ema20": 99.5,
                  "entry_setup_tag": "DOWNSIDE EXHAUSTION", "entry_setup_bias": "watch for reversal UP (calls)"}
        expr = {"branch_expressions": [{"direction": "CALLS", "structure_family": "call_debit_spread", "structure_label": "x", "expression_objective": "y", "trigger": "t", "greek_dollar_plan": {"defined_risk": {}}}]}
        approval = {"trade_allowed": True, "broker_order_allowed": False, "decision": "permit",
                    "created_ts": (now - timedelta(days=2)).isoformat(), "blocking_reasons": []}
        card = build_card(signal, expr, approval, now=now)
        self.assertEqual(card["state"], "BLOCKED")
        self.assertIn("approval_expired", card["authority"]["blockers"])

    def test_correct_hash_but_expired_overlay_rejected(self) -> None:
        from scripts.agents.governance_policy import policy_sha256
        overlay = {"authority": "diagnostic_shadow_overlay", "enabled": True,
                   "governance_policy_sha256": policy_sha256(),
                   "generated_at": (datetime.now(UTC) - timedelta(hours=5)).isoformat(),
                   "max_abs_weight_delta": 0.03,
                   "adjustments": {"pressure_score": {"weight_delta": 0.03}}}
        with patch.dict(os.environ, {spine.REALTIME_ADJUST_ENV: "1"}):
            out, applied = spine._apply_realtime_adjustments({"pressure_score": 0.10}, overlay)
        self.assertEqual(out["pressure_score"], 0.10)
        self.assertEqual(applied, [])


    def test_fake_schema_approval_rejected_by_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "approval_decision.json"
            fake.write_text(json.dumps({"schema_version": "robinhood_beta_execution.v1",
                "trade_allowed": True, "broker_order_allowed": False,
                "permissions": {"place_order": True},
                "created_ts": datetime.now(UTC).isoformat()}), encoding="utf-8")
            contract = root / "contract.json"; contract.write_text("{}", encoding="utf-8")
            resolved = resolve_approval_decision(fake, contract)
            self.assertFalse(resolved["trade_allowed"])
            self.assertIn(resolved.get("resolution_source"), {"invalid_generation:schema", "invalid_generation:manifest"})

    def test_settlement_seam_classifies_and_receipts(self) -> None:
        from scripts.agents import settlement
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "outputs" / "observer_drop.json"
            with patch.object(settlement, "REPO_ROOT", root), patch.object(settlement, "RECEIPTS_PATH", root / "outputs" / "settlement_receipts.jsonl"):
                receipt = settlement.settle_artifact(target, '{"ok": true}')
                self.assertEqual(receipt["kind"], "observer")
                self.assertEqual(target.read_text(encoding="utf-8"), '{"ok": true}')
                with self.assertRaises(PermissionError):
                    settlement.settle_artifact(root / "outputs" / "evil.json", "x")

    def test_tampered_generation_blocks_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            approval = root / "approval_decision.json"
            approval.write_text(json.dumps({
                "object_name": "approval_decision", "schema_version": "agent_language.v1",
                "authority": "authoritative_permission_gate", "symbol": "SPY",
                "decision": "hold", "trade_allowed": False, "broker_order_allowed": False,
                "required_human_action": "none",
                "permissions": {"read_market_data": True, "place_order": False},
                "blocking_reasons": ["controller_hold"], "risk_flags": [],
                "risk_limits": {"max_capital_risk_pct": 0.0, "risk_state": "PROBE"},
                "freshness": {"stale_inputs": []},
                "created_ts": datetime.now(UTC).isoformat(), "run_id": "r1"}), encoding="utf-8")
            from scripts.agents.agent_language_views import sha256_file
            manifest = {"schema": "sharpedge.generation_manifest.v1", "generated_at": datetime.now(UTC).isoformat(),
                        "complete": True, "entries": [{"path": "outputs/approval_decision.json", "sha256": "0"*64, "bytes": 1}]}
            (root / "generation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            contract = root / "contract.json"; contract.write_text("{}", encoding="utf-8")
            resolved = resolve_approval_decision(approval, contract)
            self.assertEqual(resolved.get("resolution_source"), "invalid_generation:manifest")
            self.assertFalse(resolved["trade_allowed"])

    def test_overlay_producers_emit_policy_hash(self) -> None:
        from scripts.agents.governance_policy import policy_sha256
        import importlib.util
        spec = importlib.util.spec_from_file_location("sra", Path("cockpit/spine_realtime_auditor.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        overlay = mod.build_adjustment_overlay({"x": {"weight_delta": 0.01, "action": "up", "samples": 9, "hit_rate": 0.6}}, 8)
        self.assertEqual(overlay["governance_policy_sha256"], policy_sha256())


    def test_env_cannot_weaken_floors_in_subprocess(self) -> None:
        import subprocess as _sp
        code = (
            "from scripts.agents.agent_v1_decision import MIN_STANDARD_SAMPLE_N, MAX_CURRENT_AGE_DAYS;"
            "from scripts.agents.controller_agent import MIN_CONTROLLER_CONFIDENCE;"
            "print(MIN_STANDARD_SAMPLE_N, MAX_CURRENT_AGE_DAYS, MIN_CONTROLLER_CONFIDENCE)"
        )
        env = dict(os.environ, AGENT_V1_MIN_STANDARD_SAMPLE_N="0",
                   AGENT_V1_MAX_CURRENT_AGE_DAYS="999", CONTROLLER_MIN_CONFIDENCE="0.01")
        r = _sp.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=".")
        self.assertEqual(r.returncode, 0, r.stderr)
        sample_n, max_age, controller = r.stdout.split()
        self.assertGreaterEqual(int(sample_n), 30)
        self.assertLessEqual(int(max_age), 3)
        self.assertGreaterEqual(float(controller), 0.55)

    def test_approval_is_expired_helper_directly(self) -> None:
        from scripts.agents.agent_language_views import approval_is_expired
        fresh = {"created_ts": datetime.now(UTC).isoformat()}
        old = {"created_ts": (datetime.now(UTC) - timedelta(days=2)).isoformat()}
        future = {"created_ts": (datetime.now(UTC) + timedelta(days=1)).isoformat()}
        self.assertFalse(approval_is_expired(fresh))
        self.assertTrue(approval_is_expired(old))
        self.assertTrue(approval_is_expired(future))
        self.assertTrue(approval_is_expired({}))


    def test_require_constants_cannot_be_weakened(self) -> None:
        import subprocess as _sp
        code = ("from scripts.agents.robinhood_beta_execution import "
                "BETA_REQUIRE_PRICE_LIMIT, BETA_REQUIRE_DEFINED_RISK;"
                "print(BETA_REQUIRE_PRICE_LIMIT, BETA_REQUIRE_DEFINED_RISK)")
        env = dict(os.environ, ROBINHOOD_BETA_REQUIRE_PRICE_LIMIT="0",
                   ROBINHOOD_BETA_REQUIRE_DEFINED_RISK="0")
        r = _sp.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=".")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["True", "True"])

    def test_card_rejects_fake_schema_raw_approval(self) -> None:
        from scripts.agents.operator_decision_card import build_card
        now = datetime.now(UTC)
        signal = {"ts": now.isoformat(), "symbol": "SPY", "spot": 101.0, "vwap": 100.0,
                  "ema9": 100.5, "ema20": 99.5, "ema9_slope_5": 0.2,
                  "entry_setup_tag": "X", "entry_setup_bias": "calls"}
        fake = {"trade_allowed": True, "broker_order_allowed": True, "created_ts": now.isoformat(),
                "permissions": {"place_order": True}, "blocking_reasons": []}
        card = build_card(signal, {}, fake, now=now)
        self.assertEqual(card["state"], "BLOCKED")

    def test_unsigned_permissive_approval_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outs = root / "outputs"; outs.mkdir()
            approval = outs / "approval_decision.json"
            approval.write_text(json.dumps({
                "object_name": "approval_decision", "schema_version": "agent_language.v1",
                "authority": "authoritative_permission_gate", "symbol": "SPY",
                "decision": "permit", "trade_allowed": True, "broker_order_allowed": False,
                "required_human_action": "none",
                "permissions": {"place_order": False}, "blocking_reasons": [], "risk_flags": [],
                "risk_limits": {"max_capital_risk_pct": 0.2, "risk_state": "PROBE"},
                "freshness": {}, "created_ts": datetime.now(UTC).isoformat()}), encoding="utf-8")
            import hashlib as _hl
            man = {"schema": "sharpedge.generation_manifest.v1", "generated_at": datetime.now(UTC).isoformat(),
                   "complete": True, "entries": [{"path": "outputs/approval_decision.json",
                   "sha256": _hl.sha256(approval.read_bytes()).hexdigest(), "bytes": approval.stat().st_size}]}
            (outs / "generation_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            contract = outs / "contract.json"; contract.write_text("{}", encoding="utf-8")
            resolved = resolve_approval_decision(approval, contract)
            self.assertFalse(resolved["trade_allowed"])
            self.assertEqual(resolved.get("resolution_source"), "invalid_generation:schema")

    def test_missing_manifest_blocks_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            approval = root / "approval_decision.json"
            approval.write_text(json.dumps({"trade_allowed": False}), encoding="utf-8")
            contract = root / "contract.json"; contract.write_text("{}", encoding="utf-8")
            resolved = resolve_approval_decision(approval, contract)
            self.assertEqual(resolved.get("resolution_source"), "invalid_generation:manifest")
            # Exact reason isolates the required-manifest branch (B2 mutant).
            self.assertEqual(resolved.get("blocking_reasons"), ["generation_manifest_missing"])

    def test_approval_must_be_listed_in_generation(self) -> None:
        # Kills B2 membership: valid manifest that does NOT list the approval.
        payload = {"object_name": "approval_decision", "schema_version": "agent_language.v1",
                   "authority": "authoritative_permission_gate", "symbol": "SPY",
                   "decision": "hold", "trade_allowed": False, "broker_order_allowed": False,
                   "required_human_action": "none", "permissions": {"place_order": False},
                   "blocking_reasons": ["controller_hold"], "risk_flags": [],
                   "risk_limits": {"max_capital_risk_pct": 0.0, "risk_state": "PROBE"},
                   "freshness": {}, "created_ts": datetime.now(UTC).isoformat()}
        with tempfile.TemporaryDirectory() as tmp:
            outs = Path(tmp) / "outputs"; outs.mkdir(parents=True)
            approval = outs / "approval_decision.json"
            approval.write_text(json.dumps(payload), encoding="utf-8")
            other = outs / "journal.json"; other.write_text("{}", encoding="utf-8")
            import hashlib as _hl
            man = {"schema": "sharpedge.generation_manifest.v1", "generated_at": datetime.now(UTC).isoformat(),
                   "complete": True, "entries": [{"path": "outputs/journal.json",
                   "sha256": _hl.sha256(other.read_bytes()).hexdigest(), "bytes": other.stat().st_size}]}
            (outs / "generation_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            contract = outs / "contract.json"; contract.write_text("{}", encoding="utf-8")
            resolved = resolve_approval_decision(approval, contract)
            self.assertEqual(resolved.get("blocking_reasons"), ["approval_not_in_generation"])


    def _valid_generation(self, root: Path, payload: dict) -> Path:
        outs = root / "outputs"; outs.mkdir(parents=True, exist_ok=True)
        approval = outs / "approval_decision.json"
        approval.write_text(json.dumps(payload), encoding="utf-8")
        import hashlib as _hl
        man = {"schema": "sharpedge.generation_manifest.v1", "generated_at": datetime.now(UTC).isoformat(),
               "complete": True, "entries": [{"path": "outputs/approval_decision.json",
               "sha256": _hl.sha256(approval.read_bytes()).hexdigest(), "bytes": approval.stat().st_size}]}
        (outs / "generation_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        contract = outs / "contract.json"; contract.write_text("{}", encoding="utf-8")
        return approval, contract

    def test_fake_schema_blocked_even_with_valid_manifest(self) -> None:
        # Kills M_SCHEMA: schema layer must bite when manifest layer passes.
        payload = {"schema_version": "robinhood_beta_execution.v1", "trade_allowed": False,
                   "broker_order_allowed": False, "permissions": {"place_order": True},
                   "created_ts": datetime.now(UTC).isoformat()}
        with tempfile.TemporaryDirectory() as tmp:
            approval, contract = self._valid_generation(Path(tmp), payload)
            resolved = resolve_approval_decision(approval, contract)
            self.assertEqual(resolved.get("blocking_reasons"), ["approval_schema_invalid"])
            self.assertEqual(resolved.get("resolution_source"), "invalid_generation:schema")

    def test_invalid_mac_blocks_even_when_not_permissive(self) -> None:
        # Kills B3 mac-verify: present-but-wrong MAC is a hard block.
        payload = {"object_name": "approval_decision", "schema_version": "agent_language.v1",
                   "authority": "authoritative_permission_gate", "symbol": "SPY",
                   "decision": "hold", "trade_allowed": False, "broker_order_allowed": False,
                   "required_human_action": "none", "permissions": {"place_order": False},
                   "blocking_reasons": ["controller_hold"], "risk_flags": [],
                   "risk_limits": {"max_capital_risk_pct": 0.0, "risk_state": "PROBE"},
                   "freshness": {}, "created_ts": datetime.now(UTC).isoformat(),
                   "authority_mac": "0" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            approval, contract = self._valid_generation(Path(tmp), payload)
            resolved = resolve_approval_decision(approval, contract)
            self.assertEqual(resolved.get("blocking_reasons"), ["approval_mac_invalid"])

    def test_confluence_overlay_wrong_hash_rejected(self) -> None:
        # Kills B4 pin-constant confluence + enabled opt-in: fully-formed
        # overlay with WRONG policy hash must apply nothing.
        import importlib.util
        spec = importlib.util.spec_from_file_location("cz", Path("cockpit/confluence_zones.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        pts = [{"kind": "k1", "name": "n1", "weight": 2.0}]
        base = {"schema": mod._ADJUSTMENT_SCHEMA, "authority": mod._SHADOW_AUTHORITY,
                "enabled": True, "generated_at": datetime.now(UTC).isoformat(),
                "multiplier_bounds": [0.5, 2.0],
                "adjustments": {"k1": {"multiplier": 2.0}}}
        with patch.dict(os.environ, {mod.REALTIME_ADJUST_ENV: "1"}):
            _pts, applied = mod._apply_weight_overlay([dict(pts[0])], {**base, "governance_policy_sha256": "0" * 64})
            self.assertEqual(applied, [])
            _pts2, applied2 = mod._apply_weight_overlay([dict(pts[0])], {**base,
                "governance_policy_sha256": "d56579e6d2d7734af51ebe08fe85249fb7ce1aa21d9fc467092d334b230cbcca"})
            self.assertEqual(len(applied2), 1)


    def test_card_rejects_unsigned_and_badmac_permissive(self) -> None:
        from scripts.agents.operator_decision_card import build_card
        now = datetime.now(UTC)
        signal = {"ts": now.isoformat(), "symbol": "SPY", "spot": 101.0, "vwap": 100.0,
                  "ema9": 100.5, "ema20": 99.5, "ema9_slope_5": 0.2,
                  "entry_setup_tag": "X", "entry_setup_bias": "calls"}
        ident = {"object_name": "approval_decision", "schema_version": "agent_language.v1",
                 "authority": "authoritative_permission_gate", "trade_allowed": True,
                 "broker_order_allowed": False, "created_ts": now.isoformat(),
                 "permissions": {"place_order": False}, "blocking_reasons": []}
        card1 = build_card(signal, {}, dict(ident), now=now)  # unsigned
        self.assertEqual(card1["state"], "BLOCKED")
        card2 = build_card(signal, {}, {**ident, "authority_mac": "0" * 64}, now=now)
        self.assertEqual(card2["state"], "BLOCKED")


    def test_resolved_signed_approval_reaches_card_trigger(self) -> None:
        # Regression (VERDICT4): resolver annotates resolution_source onto
        # the signed payload; card MAC check must not false-block it.
        from scripts.agents.operator_decision_card import build_card
        from scripts.agents.writer_authority import sign_authority_payload
        now = datetime.now(UTC)
        payload = {"object_name": "approval_decision", "schema_version": "agent_language.v1",
                   "authority": "authoritative_permission_gate", "symbol": "SPY",
                   "decision": "permit", "trade_allowed": True, "broker_order_allowed": False,
                   "required_human_action": "none", "permissions": {"place_order": False},
                   "blocking_reasons": [], "risk_flags": [],
                   "risk_limits": {"max_capital_risk_pct": 0.2, "risk_state": "PROBE"},
                   "freshness": {}, "created_ts": now.isoformat()}
        payload["authority_mac"] = sign_authority_payload(payload)
        with tempfile.TemporaryDirectory() as tmp:
            approval, contract = self._valid_generation(Path(tmp), payload)
            resolved = resolve_approval_decision(approval, contract)
            self.assertEqual(resolved.get("resolution_source"), "canonical")
            signal = {"ts": now.isoformat(), "symbol": "SPY", "spot": 101.0, "vwap": 100.0,
                      "ema9": 100.5, "ema20": 99.5, "ema9_slope_5": 0.2,
                      "entry_setup_tag": "X", "entry_setup_bias": "calls",
                      "gamma_regime": "negative", "vol_mult": 1.8, "mom15": 0.2}
            expr = {"branch_expressions": [{"direction": "CALLS", "structure_family": "call_debit_spread",
                    "structure_label": "101/103 call debit spread",
                    "expression_objective": "defined-risk upside participation",
                    "greek_dollar_plan": {"defined_risk": {"max_loss_dollars": 75}}}]}
            card = build_card(signal, expr, resolved, now=now)
            self.assertEqual(card["state"], "TRIGGER_READY")


    def test_key_file_mode_enforced(self) -> None:
        # Mutation C killer (VERDICT5): removing the mode check must fail here.
        import subprocess as _sp, tempfile as _tf, shutil as _sh
        child = (
            "from scripts.agents.writer_authority import authority_key\n"
            "try:\n"
            "    authority_key(); print('LOADED')\n"
            "except RuntimeError:\n"
            "    print('REFUSED')\n"
        )
        with _tf.TemporaryDirectory() as td:
            stage = Path(td)
            (stage / "scripts" / "agents").mkdir(parents=True)
            (stage / "outputs").mkdir()
            _sh.copy("scripts/agents/writer_authority.py", stage / "scripts" / "agents" / "writer_authority.py")
            (stage / "scripts" / "__init__.py").write_text("", encoding="utf-8")
            (stage / "scripts" / "agents" / "__init__.py").write_text("", encoding="utf-8")
            (stage / "outputs" / ".authority_key").write_bytes(b"k" * 32)
            os.chmod(stage / "outputs" / ".authority_key", 0o644)
            script = stage / "child.py"; script.write_text(child, encoding="utf-8")
            env = {k: v for k, v in os.environ.items() if k != "SHARPEDGE_AUTHORITY_KEY"}
            r = _sp.run([sys.executable, str(script)], capture_output=True, text=True, cwd=str(stage), env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "REFUSED")
            os.chmod(stage / "outputs" / ".authority_key", 0o600)
            r2 = _sp.run([sys.executable, str(script)], capture_output=True, text=True, cwd=str(stage), env=env)
            self.assertEqual(r2.stdout.strip(), "LOADED")


if __name__ == "__main__":
    unittest.main()
