#!/usr/bin/env python3
"""Helpers for consuming canonical agent-language objects with legacy fallback."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return read_json_status(path)["payload"]


def read_json_status(path: Path) -> dict[str, Any]:
    """Read JSON without hiding corruption behind the same value as missing.

    Returns payload plus a status in {ok, missing, corrupt, invalid_shape}.
    Non-dict JSON is treated as invalid_shape for artifact consumers.
    """
    if not path.exists():
        return {"status": "missing", "payload": {}, "error": None}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"status": "corrupt", "payload": {}, "error": str(exc)}
    if not isinstance(payload, dict):
        return {"status": "invalid_shape", "payload": {}, "error": "top-level JSON is not an object"}
    return {"status": "ok", "payload": payload, "error": None}


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Publish text via a same-directory temp file, fsync, and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def verify_generation_manifest(manifest_path: Path) -> dict[str, Any]:
    """Reader-side integrity verification for a settled generation bundle.

    Returns {valid, problems[], entries[]} — valid only if every listed
    file exists and its current SHA-256 matches the manifest. Consumers
    should treat invalid as BLOCKED (mixed/tampered generation).
    """
    status = read_json_status(manifest_path)
    if status["status"] != "ok":
        return {"valid": False, "problems": [f"manifest_{status['status']}"], "entries": []}
    manifest = status["payload"]
    problems: list[str] = []
    entries = manifest.get("entries") or []
    if not entries:
        problems.append("manifest_empty")
    for entry in entries:
        rel = entry.get("path")
        expected = entry.get("sha256")
        # Resolve relative entries beside the manifest first (production
        # shape), falling back to CWD-relative for legacy manifests.
        path = None
        if rel:
            beside = manifest_path.parent / Path(rel).name
            cwd_rel = Path(rel)
            path = beside if beside.exists() else cwd_rel
        actual = sha256_file(path) if path else None
        if actual is None:
            problems.append(f"missing:{rel}")
        elif actual != expected:
            problems.append(f"hash_mismatch:{rel}")
    return {"valid": not problems, "problems": problems, "entries": entries}


def approval_is_expired(approval: dict[str, Any], ttl_hours: float = 12) -> bool:
    """True if approval artifact is missing-timestamp or older than TTL.

    Every permission-consuming boundary must call this (OBS-12); expired
    approval is treated as no approval regardless of copied freshness.
    """
    from datetime import UTC, datetime, timedelta

    created = approval.get("created_ts")
    if not isinstance(created, str) or not created:
        return True
    try:
        parsed = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    age = datetime.now(UTC) - parsed.astimezone(UTC)
    return age < timedelta(0) or age > timedelta(hours=ttl_hours)


def derive_readiness(operator_action: str) -> str:
    if operator_action == "review_trade_plan":
        return "review"
    if operator_action == "monitor_only":
        return "monitor"
    return "blocked"


def resolve_workflow_state(
    workflow_state_path: Path,
    brief_path: Path,
    contract_path: Path,
) -> dict[str, Any]:
    workflow = read_json(workflow_state_path)
    if workflow:
        return workflow

    brief = read_json(brief_path)
    contract = read_json(contract_path)
    operator_action = str(brief.get("operator_action", "stand_down"))
    return {
        "symbol": brief.get("symbol", contract.get("symbol", "SPY")),
        "state": {
            "lifecycle_stage": (
                "approval_pending_operator"
                if contract.get("decision") == "operator_confirm_required"
                else "monitor_only"
                if contract.get("decision") == "monitor"
                else "blocked"
            ),
            "operator_action": operator_action,
            "readiness": derive_readiness(operator_action),
            "broker_integration_status": contract.get(
                "broker_integration_status",
                brief.get("summary", {}).get("broker_integration_status", "unknown"),
            ),
            "monitoring_mode": contract.get(
                "monitoring_mode",
                brief.get("summary", {}).get("monitoring_mode", "unknown"),
            ),
        },
        "market_context": {
            "gap_direction": brief.get("focus", {}).get("gap_direction"),
            "gap_fill_level": brief.get("focus", {}).get("gap_fill_level"),
            "option_side_watch": brief.get("focus", {}).get("option_side_watch"),
            "spot": brief.get("focus", {}).get("spot"),
            "atm_strike": brief.get("focus", {}).get("atm_strike"),
            "dealer_state_hint": brief.get("focus", {}).get("dealer_state_hint"),
        },
        "historical_context": brief.get("historical_hints", {"available": False}),
        "blockers": contract.get("blocking_reasons", []),
        "risk_flags": contract.get("risk_flags", []),
        "freshness": contract.get("freshness", {}),
    }


def _blocked_approval(reason: str, source: str) -> dict[str, Any]:
    return {
        "symbol": "SPY",
        "decision": "blocked",
        "trade_allowed": False,
        "broker_order_allowed": False,
        "required_human_action": "none",
        "permissions": {},
        "risk_limits": {"max_capital_risk_pct": 0.0, "risk_state": "missing"},
        "blocking_reasons": [reason],
        "risk_flags": ["freshness_gate_failed"],
        "freshness": {},
        "resolution_source": source,
    }


def validate_approval_schema(approval: dict[str, Any]) -> list[str]:
    """Strict identity/type/coherence validation (OBS-08 residual).

    A canonical approval must carry the expected object identity, the
    authoritative permission-gate label, boolean permission fields, and
    coherent permission combinations. Anything else is schema-invalid.
    """
    problems: list[str] = []
    if approval.get("object_name") != "approval_decision":
        problems.append("object_name_mismatch")
    if approval.get("schema_version") != "agent_language.v1":
        problems.append("schema_version_mismatch")
    if approval.get("authority") != "authoritative_permission_gate":
        problems.append("authority_label_mismatch")
    if not isinstance(approval.get("trade_allowed"), bool):
        problems.append("trade_allowed_not_bool")
    if not isinstance(approval.get("broker_order_allowed"), bool):
        problems.append("broker_order_allowed_not_bool")
    perms = approval.get("permissions")
    if not isinstance(perms, dict):
        problems.append("permissions_not_object")
    elif perms.get("place_order") is True:
        problems.append("place_order_permission_present")
    if approval.get("broker_order_allowed") is True and not approval.get("trade_allowed"):
        problems.append("broker_without_trade_permission")
    if approval.get("trade_allowed") and approval.get("blocking_reasons"):
        problems.append("trade_allowed_with_blockers")
    return problems


def resolve_approval_decision(
    approval_decision_path: Path,
    contract_path: Path,
) -> dict[str, Any]:
    approval_status = read_json_status(approval_decision_path)
    approval = approval_status["payload"]
    if approval_status["status"] == "ok" and approval:
        # Generation integrity (OBS-04): if a settlement manifest exists
        # beside this artifact, it must verify; tamper/mixed generation
        # fails closed at every authority-consuming resolver.
        manifest_path = approval_decision_path.parent / "generation_manifest.json"
        # B2: manifest is REQUIRED beside canonical authority, and the
        # approval artifact itself must be a listed, hash-matching member.
        if not manifest_path.exists():
            return _blocked_approval("generation_manifest_missing", "invalid_generation:manifest")
        verdict = verify_generation_manifest(manifest_path)
        if not verdict["valid"]:
            return _blocked_approval("generation_manifest_invalid", "invalid_generation:manifest")
        _listed = {Path(str(e.get("path"))).name for e in verdict.get("entries", [])}
        if approval_decision_path.name not in _listed:
            return _blocked_approval("approval_not_in_generation", "invalid_generation:manifest")
        from scripts.agents.writer_authority import verify_authority_payload
        mac = approval.get("authority_mac")
        if mac is not None and not verify_authority_payload(approval, mac):
            return _blocked_approval("approval_mac_invalid", "invalid_generation:schema")
        if approval.get("trade_allowed") and not verify_authority_payload(approval, mac):
            # B3: permissive authority must be authenticated; unsigned
            # label forgery can no longer mint permission.
            return _blocked_approval("approval_unsigned_permissive", "invalid_generation:schema")
        schema_problems = validate_approval_schema(approval)
        if schema_problems:
            blocked = _blocked_approval("approval_schema_invalid", "invalid_generation:schema")
            blocked["schema_problems"] = schema_problems
            return blocked
        if approval_is_expired(approval):
            blocked = _blocked_approval("approval_expired", "invalid_generation:expired")
            blocked["symbol"] = approval.get("symbol", "SPY")
            return blocked
        resolved = dict(approval)
        resolved.setdefault("resolution_source", "canonical")
        return resolved
    if approval_status["status"] in {"corrupt", "invalid_shape"}:
        # Corruption must never be silently reconstructed into permission.
        # Missing canonical approval may fall back for legacy continuity;
        # a present-but-unreadable authority artifact is a hard stop.
        return {
            "symbol": "SPY",
            "decision": "blocked",
            "trade_allowed": False,
            "broker_order_allowed": False,
            "required_human_action": "none",
            "permissions": {},
            "risk_limits": {"max_capital_risk_pct": 0.0, "risk_state": "missing"},
            "blocking_reasons": ["approval_corrupt"],
            "risk_flags": ["freshness_gate_failed"],
            "freshness": {},
            "resolution_source": f"invalid_generation:{approval_status['status']}",
        }

    # OBS-01 residual (settlement): missing canonical authority fails closed.
    # Legacy fallback may still render informational state elsewhere, but it
    # must never manufacture affirmative permission.
    return {
        "symbol": "SPY",
        "decision": "blocked",
        "trade_allowed": False,
        "broker_order_allowed": False,
        "required_human_action": "none",
        "permissions": {},
        "risk_limits": {"max_capital_risk_pct": 0.0, "risk_state": "missing"},
        "blocking_reasons": ["approval_missing"],
        "risk_flags": ["freshness_gate_failed"],
        "freshness": {},
        "resolution_source": "invalid_generation:missing",
    }


def resolve_execution_plan(
    execution_plan_path: Path,
    brief_path: Path,
    contract_path: Path,
    beta_path: Path,
) -> dict[str, Any]:
    plan = read_json(execution_plan_path)
    if plan:
        return plan

    brief = read_json(brief_path)
    contract = read_json(contract_path)
    beta = read_json(beta_path)
    required_approvals = list(beta.get("required_approvals", []))
    required_human_action = contract.get("required_human_action", "none")
    if required_human_action != "none":
        required_approvals.insert(0, required_human_action)

    return {
        "symbol": brief.get("symbol", contract.get("symbol", "SPY")),
        "plan_status": (
            "approval_pending_operator"
            if contract.get("decision") == "operator_confirm_required"
            else "monitor_only"
            if contract.get("decision") == "monitor"
            else "blocked"
        ),
        "objective": brief.get("headline", "No execution objective available."),
        "intended_action": brief.get("operator_action", "stand_down"),
        "steps": brief.get("next_steps", []),
        "prerequisites": {
            "blocking_reasons": contract.get("blocking_reasons", []),
            "stale_inputs": contract.get("freshness", {}).get("stale_inputs", []),
            "required_approvals": required_approvals,
        },
        "reference_context": {
            "option_side_watch": brief.get("focus", {}).get("option_side_watch"),
            "spot": brief.get("focus", {}).get("spot"),
            "atm_strike": brief.get("focus", {}).get("atm_strike"),
            "gap_fill_level": brief.get("focus", {}).get("gap_fill_level"),
            "max_capital_risk_pct": contract.get("max_capital_risk_pct", 0.0),
        },
        "capability_context": beta.get("beta_capabilities", {}),
    }


def resolve_journal(
    journal_path: Path,
    session_review_path: Path,
) -> dict[str, Any]:
    journal = read_json(journal_path)
    if journal:
        return journal

    review = read_json(session_review_path)
    latest = review.get("latest_entry", {})
    return {
        "entries_reviewed": review.get("journal_entries_reviewed", 0),
        "latest_entry": {
            "operator_action": latest.get("operator_action"),
            "headline": latest.get("headline"),
        },
        "recurring_patterns": {
            "top_blockers": review.get("top_blockers", []),
        },
        "lessons": [],
    }
