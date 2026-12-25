#!/usr/bin/env python3
"""Build a self-recursive observer drop for the SharpEdge research station.

This module is intentionally downstream and non-authoritative. It reads the
canonical agent-language objects (workflow_state, execution_plan,
approval_decision, journal), audits how promotion logic is behaving, creates
in-memory candidate forks for study, grades evidence/certainty without
laundering confidence, and writes a pickup packet with recommended human
actions for Kurtis.

Authority rule:
    approval_decision remains the only authoritative permission object.
    This observer may recommend research/governance actions, but it never
    grants trade permission, never modifies canonical artifacts, and never
    promotes a candidate. Candidate forks are hypotheses only.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

try:
    from scripts.agents.agent_language_views import (
        read_json,
        resolve_approval_decision,
        resolve_execution_plan,
        resolve_journal,
        resolve_workflow_state,
    )
except ModuleNotFoundError:  # direct script execution from scripts/agents/
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.agents.agent_language_views import (  # type: ignore
        read_json,
        resolve_approval_decision,
        resolve_execution_plan,
        resolve_journal,
        resolve_workflow_state,
    )

try:
    from scripts.agents.paths import outputs_dir as _outputs_dir
except ModuleNotFoundError:  # loose-script execution
    from paths import outputs_dir as _outputs_dir
OUTDIR = _outputs_dir()  # portable: SHARPEDGE_HOME-aware (paths.py); legacy CWD form preserved when unset+derived-clean
WORKFLOW_STATE_JSON = OUTDIR / "workflow_state.json"
EXECUTION_PLAN_JSON = OUTDIR / "execution_plan.json"
APPROVAL_DECISION_JSON = OUTDIR / "approval_decision.json"
JOURNAL_JSON = OUTDIR / "journal.json"
BRIEF_JSON = OUTDIR / "operator_brief.json"
CONTRACT_JSON = OUTDIR / "agent_v1_decision.json"
SESSION_REVIEW_JSON = OUTDIR / "operator_session_review.json"
BETA_JSON = OUTDIR / "robinhood_beta_execution.json"
DASHBOARD_JSON = OUTDIR / "morning_open_dashboard.json"
OUT_JSON = OUTDIR / "observer_drop.json"
OUT_TXT = OUTDIR / "observer_drop.txt"

SCHEMA_VERSION = "self_recursive_observer_drop.v1"
RECOMMENDATION_TTL = timedelta(hours=12)
# Governance thresholds are constants here, not env-tunable.
MIN_TRADE_EDGE_FOR_CANDIDATE_STUDY = 0.55


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _now() -> datetime:
    return datetime.now(UTC)


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _input_record(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "sha256": _sha256_file(path),
        "created_ts": payload.get("created_ts"),
        "run_id": payload.get("run_id"),
        "symbol": payload.get("symbol"),
        "schema_version": payload.get("schema_version"),
    }


def load_inputs() -> dict[str, Any]:
    """Resolve canonical objects once and retain source hashes for binding."""
    workflow = resolve_workflow_state(WORKFLOW_STATE_JSON, BRIEF_JSON, CONTRACT_JSON)
    approval = resolve_approval_decision(APPROVAL_DECISION_JSON, CONTRACT_JSON)
    plan = resolve_execution_plan(EXECUTION_PLAN_JSON, BRIEF_JSON, CONTRACT_JSON, BETA_JSON)
    journal = resolve_journal(JOURNAL_JSON, SESSION_REVIEW_JSON)
    dashboard = read_json(DASHBOARD_JSON)
    brief = read_json(BRIEF_JSON)
    contract = read_json(CONTRACT_JSON)

    raw_paths = {
        "workflow_state": WORKFLOW_STATE_JSON,
        "approval_decision": APPROVAL_DECISION_JSON,
        "execution_plan": EXECUTION_PLAN_JSON,
        "journal": JOURNAL_JSON,
        "brief": BRIEF_JSON,
        "contract": CONTRACT_JSON,
        "dashboard": DASHBOARD_JSON,
    }
    raw_payloads = {key: read_json(path) for key, path in raw_paths.items()}
    return {
        "workflow": workflow,
        "approval": approval,
        "plan": plan,
        "journal": journal,
        "dashboard": dashboard,
        "brief": brief,
        "contract": contract,
        "inputs": [_input_record(path, raw_payloads[key]) for key, path in raw_paths.items()],
    }


def audit_promotion_logic(inputs: dict[str, Any]) -> dict[str, Any]:
    """Check whether the station's own promotion story is internally coherent."""
    workflow = inputs["workflow"]
    approval = inputs["approval"]
    plan = inputs["plan"]
    dashboard = inputs["dashboard"]
    brief = inputs["brief"]

    findings: list[dict[str, Any]] = []

    def add(code: str, severity: str, detail: str) -> None:
        findings.append({"code": code, "severity": severity, "detail": detail})

    run_ids = {
        "workflow": workflow.get("run_id"),
        "approval": approval.get("run_id"),
        "plan": plan.get("run_id"),
    }
    present_run_ids = {value for value in run_ids.values() if value}
    if len(present_run_ids) > 1:
        add("run_id_mismatch", "blocked", f"Canonical run_id values disagree: {sorted(present_run_ids)}")

    symbols = {
        workflow.get("symbol"),
        approval.get("symbol"),
        plan.get("symbol"),
        brief.get("symbol"),
    }
    symbols.discard(None)
    if len(symbols) > 1:
        add("symbol_mismatch", "blocked", f"Canonical symbol values disagree: {sorted(symbols)}")

    if approval.get("permissions", {}).get("place_order") and not approval.get("trade_allowed"):
        add("permission_contradiction", "blocked", "place_order permission is inconsistent with trade_allowed=false.")
    if approval.get("broker_order_allowed") and not approval.get("trade_allowed"):
        add("permission_contradiction", "blocked", "broker_order_allowed is inconsistent with trade_allowed=false.")

    trade_allowed = bool(approval.get("trade_allowed"))
    dashboard_readiness = dashboard.get("readiness")
    if trade_allowed and dashboard_readiness == "blocked":
        add("dashboard_approval_conflict", "blocked", "Approval allows trading but dashboard readiness remains blocked.")
    if not trade_allowed and dashboard_readiness in {"review", "monitor"}:
        add("dashboard_approval_conflict", "blocked", "Dashboard appears actionable while approval_decision does not allow trading.")

    approval_created = _parse_ts(approval.get("created_ts"))
    if approval_created is None:
        add("approval_timestamp_missing", "blocked", "approval_decision has no parseable created_ts; observer cannot bind its generation.")
    elif _now() - approval_created > RECOMMENDATION_TTL:
        add("approval_expired_for_observer", "blocked", "approval_decision is older than the observer recommendation TTL; treat pickup packet as stale.")

    stale_inputs = approval.get("freshness", {}).get("stale_inputs", [])
    for stale in stale_inputs:
        age = stale.get("age_days")
        if isinstance(age, (int, float)) and age < 0:
            add("future_dated_input", "blocked", f"Input {stale.get('input')} is future-dated ({age} days), which can defeat age checks.")

    if not findings:
        add("promotion_logic_coherent", "info", "Canonical run/symbol/permission/dashboard story is coherent at observation time.")

    return {
        "status": "blocked" if any(item["severity"] == "blocked" for item in findings) else "coherent",
        "run_ids": run_ids,
        "findings": findings,
    }


def fork_candidate_variants(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Create sandbox-only what-if variants. These never write canonical state."""
    approval = inputs["approval"]
    variants: list[dict[str, Any]] = []

    def variant(variant_id: str, description: str, changes: dict[str, Any]) -> None:
        variants.append(
            {
                "variant_id": variant_id,
                "description": description,
                "sandbox": True,
                "promotion_eligible": False,
                "permission_effect": "none",
                "candidate_logic_diff": changes,
                "inherited_blockers": list(approval.get("blocking_reasons", [])),
                "inherited_trade_allowed": bool(approval.get("trade_allowed")),
                "study_only": True,
            }
        )

    variant(
        "baseline_as_observed",
        "Unmodified promotion logic exactly as resolved from approval_decision.",
        {"logic_change": "none"},
    )
    variant(
        "freshness_repaired_study",
        "Study what the gate would need if all stale inputs were refreshed to current dates; does not refresh them.",
        {"hypothetical_change": "all freshness inputs current"},
    )
    variant(
        "sample_size_study",
        "Study-only variant showing why sample_n_below_30 remains a governance blocker even if other evidence improves.",
        {"hypothetical_change": "collect additional independent samples under frozen criteria"},
    )
    variant(
        "confidence_separation_study",
        "Preserve evidence_quality and trade_edge_confidence as separate channels; variant scores never feed trade permission.",
        {"hypothetical_change": "independent variant scoring with lineage dedup"},
    )
    return variants


def grade_evidence_certainty(inputs: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    approval = inputs["approval"]
    confidence = approval.get("confidence", {})
    evidence_quality = confidence.get("evidence_quality")
    trade_edge = confidence.get("trade_edge_confidence", approval.get("confidence_trade_edge"))
    stale_inputs = approval.get("freshness", {}).get("stale_inputs", [])
    blockers = list(approval.get("blocking_reasons", []))

    reasons: list[str] = []
    if audit["status"] != "coherent":
        reasons.append("promotion_logic_audit_blocked")
    if stale_inputs:
        reasons.append("stale_or_missing_inputs")
    if "sample_n_below_30" in blockers:
        reasons.append("low_sample")
    if not isinstance(trade_edge, (int, float)):
        reasons.append("trade_edge_confidence_missing")
    elif trade_edge < MIN_TRADE_EDGE_FOR_CANDIDATE_STUDY:
        reasons.append("trade_edge_confidence_below_study_floor")

    if audit["status"] != "coherent" or stale_inputs or trade_edge == 0:
        durable_evidence = "insufficient"
        certainty = "blocked"
    elif reasons:
        durable_evidence = "weak"
        certainty = "low"
    else:
        durable_evidence = "present"
        certainty = "moderate"

    return {
        "durable_evidence": durable_evidence,
        "certainty": certainty,
        "copy_of_evidence_quality": evidence_quality,
        "copy_of_trade_edge_confidence": trade_edge,
        "effective_trade_edge_confidence": trade_edge,
        "confidence_policy": "Copied from approval_decision; observer scores never increase it.",
        "reasons": reasons,
        "stale_input_count": len(stale_inputs),
        "blocking_reasons": blockers,
    }


def build_pickup_packet(inputs: dict[str, Any], audit: dict[str, Any], grades: dict[str, Any]) -> dict[str, Any]:
    approval = inputs["approval"]
    plan = inputs["plan"]
    brief = inputs["brief"]
    blockers = list(approval.get("blocking_reasons", []))
    stale_inputs = approval.get("freshness", {}).get("stale_inputs", [])

    actions: list[dict[str, Any]] = []
    if stale_inputs:
        actions.append(
            {
                "actor": "Kurtis",
                "action": "Refresh or retire stale research inputs before reconsidering promotion logic.",
                "evidence_refs": [item.get("source_ref") for item in stale_inputs],
                "observer_note": "Observer recommends a data-refresh lane; it does not refresh authoritative inputs itself.",
            }
        )
    if "sample_n_below_30" in blockers:
        actions.append(
            {
                "actor": "Kurtis",
                "action": "Approve a frozen-criteria sample-collection/research lane or explicitly keep the setup in study-only mode.",
                "evidence_refs": ["approval_decision.blocking_reasons"],
                "observer_note": "Do not lower the sample gate inside a candidate fork.",
            }
        )
    if "monitor_no_trade" in blockers:
        actions.append(
            {
                "actor": "Kurtis",
                "action": "Review why the monitor remains no-trade and whether the monitor artifact is stale or correctly vetoing.",
                "evidence_refs": ["approval_decision.source_decisions.monitor_decision"],
                "observer_note": "Observer treats monitor veto as a claim to re-derive, not a blocker to erase.",
            }
        )
    if "controller_hold" in blockers:
        actions.append(
            {
                "actor": "Kurtis",
                "action": "Review controller hold conditions against current evidence before any promotion-logic change.",
                "evidence_refs": ["approval_decision.source_decisions.controller_decision"],
                "observer_note": "No threshold change is proposed as self-promotion.",
            }
        )
    if not actions:
        actions.append(
            {
                "actor": "Kurtis",
                "action": "Review observer audit and decide whether any candidate fork merits a separately authorized experiment.",
                "evidence_refs": ["observer_drop.promotion_audit"],
                "observer_note": "Even a coherent audit does not itself grant permission.",
            }
        )

    return {
        "for_actor": "Kurtis",
        "observer_role": "recommendation_only",
        "headline": brief.get("headline") or plan.get("objective") or "Observer drop ready for participant pickup.",
        "recommended_actions_for_kurtis": actions,
        "approval_decision_echo": {
            "decision": approval.get("decision"),
            "trade_allowed": bool(approval.get("trade_allowed")),
            "broker_order_allowed": bool(approval.get("broker_order_allowed")),
            "required_human_action": approval.get("required_human_action"),
            "blocking_reasons": blockers,
            "created_ts": approval.get("created_ts"),
            "run_id": approval.get("run_id"),
        },
        "audit_status": audit["status"],
        "evidence_grade": grades["durable_evidence"],
        "certainty": grades["certainty"],
    }


def build_observer_drop() -> dict[str, Any]:
    inputs = load_inputs()
    audit = audit_promotion_logic(inputs)
    variants = fork_candidate_variants(inputs)
    grades = grade_evidence_certainty(inputs, audit)
    packet = build_pickup_packet(inputs, audit, grades)
    approval = inputs["approval"]
    created = _now()
    expires = created + RECOMMENDATION_TTL

    return {
        "schema_version": SCHEMA_VERSION,
        "created_ts": created.isoformat(),
        "expires_at": expires.isoformat(),
        "run_id": approval.get("run_id") or inputs["workflow"].get("run_id"),
        "symbol": approval.get("symbol") or inputs["workflow"].get("symbol") or "SPY",
        "authority": "recommendation_only_non_authoritative",
        "permission_effect": "none",
        "trade_allowed": False,
        "broker_order_allowed": False,
        "max_capital_risk_pct": 0.0,
        "human_action_required": "kurtis_review_and_adoption_decision",
        "forbidden_actions": [
            "submit_order",
            "modify_approval_decision",
            "modify_gate_thresholds",
            "write_canonical_artifacts",
            "self_promote_candidate_variant",
        ],
        "source_artifacts": inputs["inputs"],
        "promotion_audit": audit,
        "candidate_forks": variants,
        "evidence_grades": grades,
        "pickup_packet": packet,
        "observer_note": (
            "Self-recursive observer drop: studies the station's own promotion logic, "
            "creates sandboxed candidate forks, grades evidence, and recommends human "
            "actions. approval_decision remains the sole permission authority."
        ),
    }


def render_text(drop: dict[str, Any]) -> str:
    approval = drop["pickup_packet"]["approval_decision_echo"]
    lines = [
        "SHARPEDGE SELF-RECURSIVE OBSERVER DROP",
        "RECOMMENDATION ONLY — NOT AUTHORITY",
        "approval_decision remains the sole permission gate.",
        "",
        f"Created: {drop['created_ts']}",
        f"Expires: {drop['expires_at']}",
        f"Symbol: {drop['symbol']}",
        f"Authority: {drop['authority']}",
        f"Permission effect: {drop['permission_effect']}",
        "",
        "CANONICAL APPROVAL ECHO (verbatim summary):",
        f"decision={approval.get('decision')} trade_allowed={approval.get('trade_allowed')} broker_order_allowed={approval.get('broker_order_allowed')}",
        f"blocking_reasons={', '.join(approval.get('blocking_reasons') or []) or 'none'}",
        f"required_human_action={approval.get('required_human_action')}",
        "",
        f"Promotion audit: {drop['promotion_audit']['status']}",
        *[
            f"- [{item['severity']}] {item['code']}: {item['detail']}"
            for item in drop["promotion_audit"]["findings"]
        ],
        "",
        f"Evidence: {drop['evidence_grades']['durable_evidence']} / certainty={drop['evidence_grades']['certainty']}",
        f"Reasons: {', '.join(drop['evidence_grades']['reasons']) or 'none'}",
        "",
        "Candidate forks (sandboxed, not promotion-eligible):",
        *[f"- {item['variant_id']}: {item['description']}" for item in drop["candidate_forks"]],
        "",
        "Pickup actions for Kurtis:",
        *[
            f"- {item['action']}"
            for item in drop["pickup_packet"]["recommended_actions_for_kurtis"]
        ],
        "",
        "Forbidden: submit orders, modify approval_decision, alter gate thresholds from a fork, self-promote variants.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    drop = build_observer_drop()
    from scripts.agents.settlement import settle_artifact

    settle_artifact(OUT_JSON, json.dumps(drop, indent=2, sort_keys=True))
    settle_artifact(OUT_TXT, render_text(drop))
    print(json.dumps(drop, indent=2, sort_keys=True))
    print(f"observer_drop_certainty={drop['evidence_grades']['certainty']}")
    print(f"observer_drop_audit={drop['promotion_audit']['status']}")


if __name__ == "__main__":
    main()
