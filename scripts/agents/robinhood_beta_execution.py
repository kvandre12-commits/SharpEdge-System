#!/usr/bin/env python3
"""Build a Robinhood beta execution handoff with approval-gated shadow orders.

This layer extends the existing SharpEdge safety contract without granting live
order authority. It converts the current monitor + contract state into a beta
broker handoff that supports:

- read / monitor permissions
- order-draft intent generation
- explicit operator approval gates
- artifact-only fallback when broker integration is unavailable
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.agents.agent_language_views import (
    atomic_write_text,
    read_json,
    resolve_approval_decision,
    resolve_execution_plan,
    resolve_workflow_state,
)

try:
    from scripts.agents.paths import outputs_dir as _outputs_dir
except ModuleNotFoundError:  # loose-script execution
    from paths import outputs_dir as _outputs_dir
OUTDIR = _outputs_dir()  # portable: SHARPEDGE_HOME-aware (paths.py); legacy CWD form preserved when unset+derived-clean
MONITOR_JSON = OUTDIR / "robinhood_fvg_monitor.json"
CONTRACT_JSON = OUTDIR / "agent_v1_decision.json"
BRIEF_JSON = OUTDIR / "operator_brief.json"
DASHBOARD_JSON = OUTDIR / "morning_open_dashboard.json"
SIGNAL_JSON = OUTDIR / "signal.json"
BETA_JSON = OUTDIR / "robinhood_beta_execution.json"
WORKFLOW_STATE_JSON = OUTDIR / "workflow_state.json"
EXECUTION_PLAN_JSON = OUTDIR / "execution_plan.json"
APPROVAL_DECISION_JSON = OUTDIR / "approval_decision.json"
OUT_JSON = OUTDIR / "robinhood_beta_execution.json"
OUT_TXT = OUTDIR / "robinhood_beta_execution.txt"

BETA_PROFILE = os.getenv("ROBINHOOD_BETA_PROFILE", "approval_gated_shadow")
try:
    _env_beta_risk = float(os.getenv("ROBINHOOD_BETA_MAX_RISK_CAP_PCT", "0.25"))
except ValueError:
    _env_beta_risk = 0.25
# Environment may tighten beta risk/requirements, never weaken them.
BETA_MAX_RISK_CAP_PCT = min(_env_beta_risk, 0.25)
# OBS-03 residual: requirements are policy constants. Env may not disable them;
# the old *_REQUIRE_*=0 weakening path is removed (values recorded for audit).
BETA_REQUIRE_PRICE_LIMIT = True
BETA_REQUIRE_DEFINED_RISK = True


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def monitor_bridge_status(monitor: dict[str, Any]) -> dict[str, Any]:
    handoff = monitor.get("robinhood_mcp_handoff", {})
    bridge = handoff.get("bridge_status", {})
    if not isinstance(bridge, dict):
        return {}
    return bridge


def option_strategy_family(option_side_watch: str) -> str:
    side = str(option_side_watch or "none").lower()
    if "puts" in side:
        return "put_debit_spread" if BETA_REQUIRE_DEFINED_RISK else "long_put"
    if "calls" in side:
        return "call_debit_spread" if BETA_REQUIRE_DEFINED_RISK else "long_call"
    return "no_order_template"


def edge_token_state(signal: dict[str, Any]) -> dict[str, Any]:
    state = signal.get("edge_token_position")
    return state if isinstance(state, dict) else {}


def edge_token_mode(edge_token: dict[str, Any]) -> str:
    action = str(edge_token.get("suggested_action", "stand_down")).lower()
    if action in {"enter_call", "enter_put"}:
        return "entry"
    if action == "hold":
        return "hold"
    if action == "close_position":
        return "close"
    if action in {"flip_to_call", "flip_to_put"}:
        return "rotate"
    return "idle"


def option_side_from_token(edge_token: dict[str, Any]) -> str:
    token = edge_token.get("current_token") or {}
    closing = edge_token.get("closing_token") or {}
    side = str(token.get("side") or closing.get("side") or "").upper()
    if side == "CALLS":
        return "calls_or_call_spreads"
    if side == "PUTS":
        return "puts_or_put_spreads"
    return ""


def pressure_point_entry_token(edge_token: dict[str, Any]) -> dict[str, Any]:
    """Return the active reclaim/reject token that deserves operator review.

    This is deliberately narrower than "any setup": SharpEdge's bread-and-butter
    pressure points are failed breakdown reclaims and failed breakout rejections.
    The function only affects review labeling; it does not grant order authority.
    """
    if edge_token_mode(edge_token) != "entry":
        return {}
    token = edge_token.get("current_token") or {}
    if not isinstance(token, dict):
        return {}
    event_type = str(token.get("event_type") or "").upper()
    if event_type not in {"FAILED BREAKDOWN", "FAILED BREAKOUT"}:
        return {}
    return token


def beta_stage(
    contract: dict[str, Any], bridge: dict[str, Any], edge_token: dict[str, Any]
) -> str:
    bridge_available = bool(bridge.get("available"))
    decision = str(contract.get("decision", "hold")).lower()
    trade_allowed = bool(contract.get("trade_allowed"))
    token_mode = edge_token_mode(edge_token)

    if not bridge_available:
        return "artifact_only"
    if token_mode == "hold":
        return "position_hold"
    if token_mode == "close":
        return "close_review_ready"
    if token_mode == "rotate":
        return "rotation_queue_ready"
    if decision == "operator_confirm_required" and trade_allowed:
        return "approval_queue_ready"
    if pressure_point_entry_token(edge_token):
        return "pressure_point_review_ready"
    if decision == "monitor":
        return "quote_monitoring"
    return "blocked"


def order_preview(
    workflow: dict[str, Any],
    plan: dict[str, Any],
    approval: dict[str, Any],
    monitor: dict[str, Any],
    edge_token: dict[str, Any],
    stage: str,
) -> dict[str, Any]:
    context = plan.get("reference_context", {})
    options = monitor.get("options_context", {})
    max_risk_pct = min(
        as_float(approval.get("risk_limits", {}).get("max_capital_risk_pct")),
        BETA_MAX_RISK_CAP_PCT,
    )
    token_mode = edge_token_mode(edge_token)
    option_side_watch = (
        context.get("option_side_watch")
        or workflow.get("market_context", {}).get("option_side_watch")
        or option_side_from_token(edge_token)
    )
    strategy_family = option_strategy_family(str(option_side_watch or "none"))
    if token_mode == "close":
        strategy_family = "close_existing_position"
    pressure_token = pressure_point_entry_token(edge_token)
    draft_allowed = (
        stage
        in {
            "approval_queue_ready",
            "close_review_ready",
            "rotation_queue_ready",
        }
        and strategy_family != "no_order_template"
    )
    draft_review_allowed = (
        draft_allowed
        or stage == "pressure_point_review_ready"
        and strategy_family != "no_order_template"
    )

    return {
        "draft_allowed": draft_allowed,
        "draft_review_allowed": draft_review_allowed,
        "symbol": workflow.get("symbol", approval.get("symbol", "SPY")),
        "setup_type": "pressure_point_edge_token"
        if pressure_token
        else "gap_fill_options_context",
        "headline": plan.get("objective", "No headline available."),
        "token_action": edge_token.get("suggested_action", "stand_down"),
        "position_intent": token_mode,
        "recommended_actions": edge_token.get("recommended_actions", []),
        "option_side_watch": option_side_watch,
        "strategy_family": strategy_family,
        "entry_style": "limit_debit"
        if BETA_REQUIRE_PRICE_LIMIT
        else "marketable_limit",
        "defined_risk_required": BETA_REQUIRE_DEFINED_RISK,
        "price_limit_required": BETA_REQUIRE_PRICE_LIMIT,
        "dte_window": {
            "min": options.get("dte_min"),
            "max": options.get("dte_max"),
        },
        "reference_levels": {
            "spot": context.get("spot"),
            "atm_strike": context.get("atm_strike"),
            "gap_fill_level": context.get("gap_fill_level"),
        },
        "edge_token_context": {
            "position_state": edge_token.get("position_state"),
            "contracts_held": edge_token.get("contracts_held"),
            "current_token": edge_token.get("current_token"),
            "closing_token": edge_token.get("closing_token"),
        },
        "risk_limits": {
            "max_capital_risk_pct": round(max_risk_pct, 4),
            "source_contract_risk_pct": as_float(
                approval.get("risk_limits", {}).get("max_capital_risk_pct")
            ),
            "beta_cap_risk_pct": BETA_MAX_RISK_CAP_PCT,
        },
        "leg_selection_rules": [
            "Use near-ATM long leg aligned with option_side_watch.",
            "If defined risk is required, sell further OTM leg to cap loss.",
            "Prefer same-session thesis alignment with contract freshness and monitor context.",
        ],
        "blocked_actions": [
            "submit_order_without_operator_approval",
            "cancel_order_without_operator_approval",
            "remove_defined_risk_when_beta_requires_it",
        ],
    }


def build_payload() -> dict[str, Any]:
    monitor = read_json(MONITOR_JSON)
    signal = read_json(SIGNAL_JSON)
    workflow = resolve_workflow_state(WORKFLOW_STATE_JSON, BRIEF_JSON, CONTRACT_JSON)
    approval = resolve_approval_decision(APPROVAL_DECISION_JSON, CONTRACT_JSON)
    plan = resolve_execution_plan(
        EXECUTION_PLAN_JSON, BRIEF_JSON, CONTRACT_JSON, BETA_JSON
    )
    bridge = monitor_bridge_status(monitor)
    edge_token = edge_token_state(signal)
    stage = beta_stage(approval, bridge, edge_token)
    preview = order_preview(workflow, plan, approval, monitor, edge_token, stage)

    bridge_available = bool(bridge.get("available"))
    from scripts.agents.agent_language_views import approval_is_expired

    _expired = approval_is_expired(approval)
    approval_required = True
    # Close-review drafts are risk-reducing: they require freshness, not
    # trade permission. Entry/rotation drafts require trade_allowed too.
    _close_review = stage == "close_review_ready"
    create_order_draft_allowed = (
        bridge_available and preview["draft_allowed"] and not _expired
        and (bool(approval.get("trade_allowed")) or _close_review)
    )
    state = workflow.get("state", {})
    required_approvals = plan.get("prerequisites", {}).get("required_approvals") or [
        "operator_trade_confirmation",
        "price_limit_review",
        "defined_risk_review",
        "risk_budget_review",
    ]

    return {
        "schema_version": "robinhood_beta_execution.v1",
        "governance_policy": __import__("scripts.agents.governance_policy", fromlist=["policy_binding"]).policy_binding(),
        "created_ts": utc_now(),
        "beta_profile": BETA_PROFILE,
        "beta_stage": stage,
        "symbol": workflow.get("symbol", approval.get("symbol", "SPY")),
        "headline": plan.get("objective", "No headline available."),
        "operator_action": plan.get(
            "intended_action", state.get("operator_action", "stand_down")
        ),
        "readiness": state.get("readiness", "blocked"),
        "broker_integration_status": state.get(
            "broker_integration_status",
            bridge.get("status", "unknown"),
        ),
        "monitoring_mode": state.get(
            "monitoring_mode",
            bridge.get("fallback_mode", "artifact_only_manual_review"),
        ),
        "trade_allowed": bool(approval.get("trade_allowed")),
        "approval_expired": _expired,
        "approval_required": approval_required,
        "edge_token_position": edge_token,
        "blocking_reasons": approval.get("blocking_reasons", []),
        "risk_flags": approval.get("risk_flags", []),
        "beta_capabilities": {
            # Bridge availability alone never grants read capabilities;
            # canonical approval permission must affirmatively allow each read.
            "read_account_status": bridge_available and bool(approval.get("permissions", {}).get("read_account_status")),
            "read_positions": bridge_available and bool(approval.get("permissions", {}).get("read_positions")),
            "read_option_chain": bridge_available and bool(approval.get("permissions", {}).get("read_option_chain")),
            "monitor_quotes": bridge_available and bool(approval.get("permissions", {}).get("monitor_quotes")),
            "create_order_draft": create_order_draft_allowed,
            "submit_order": False,
            "replace_order": False,
            "cancel_order_without_operator_approval": False,
        },
        "required_approvals": required_approvals,
        "order_preview": preview,
        "robinhood_beta_handoff": {
            "server": bridge.get("server", "robinhood-trading"),
            "agent": bridge.get("agent", "code-puppy"),
            "bridge_available": bridge_available,
            "bridge_status": bridge,
            "intent": "approval_gated_shadow_order_management",
            "mode": "beta_shadow_execution",
            "draft_intent": preview["position_intent"],
            "manual_review_required": True,
            "fallback_mode": (
                "artifact_only_shadow_review"
                if not bridge_available
                else "approval_queue_shadow_draft"
            ),
            "permitted_actions": [
                "read_account_status",
                "read_positions",
                "read_option_chain",
                "monitor_underlying_quote",
                "monitor_option_quotes",
                "create_order_draft"
                if create_order_draft_allowed
                else "artifact_only_order_preview",
            ],
            "blocked_actions": [
                "submit_order_without_operator_approval",
                "replace_order_without_operator_approval",
                "cancel_order_without_operator_approval",
            ],
        },
    }


def render_text(payload: dict[str, Any]) -> str:
    preview = payload["order_preview"]
    caps = payload["beta_capabilities"]
    return (
        "\n".join(
            [
                "ROBINHOOD BETA EXECUTION HANDOFF",
                "ADVISORY SHADOW ONLY — approval_decision remains the sole permission gate.",
                f"Created: {payload['created_ts']}",
                f"Symbol: {payload['symbol']}",
                f"Beta profile: {payload['beta_profile']}",
                f"Beta stage: {payload['beta_stage']}",
                f"Headline: {payload['headline']}",
                f"Readiness: {payload['readiness']}",
                f"Broker integration: {payload['broker_integration_status']}",
                "",
                f"Trade allowed by contract: {payload['trade_allowed']}",
                f"Create order draft allowed: {caps['create_order_draft']}",
                f"Submit order allowed: {caps['submit_order']}",
                f"Approval required: {payload['approval_required']}",
                "",
                f"Token action: {preview['token_action']}",
                f"Position intent: {preview['position_intent']}",
                f"Strategy family: {preview['strategy_family']}",
                f"Option side watch: {preview['option_side_watch']}",
                f"Entry style: {preview['entry_style']}",
                f"DTE window: {preview['dte_window']['min']} to {preview['dte_window']['max']}",
                f"Max capital risk pct: {preview['risk_limits']['max_capital_risk_pct']}",
                "",
                f"Blocking reasons: {', '.join(payload['blocking_reasons']) or 'none'}",
                f"Risk flags: {', '.join(payload['risk_flags']) or 'none'}",
                "Orders remain approval-gated in beta. No autonomous live submission.",
            ]
        )
        + "\n"
    )


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    from scripts.agents.settlement import settle_artifact

    settle_artifact(OUT_JSON, json.dumps(payload, indent=2, sort_keys=True))
    settle_artifact(OUT_TXT, render_text(payload))
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"robinhood_beta_stage={payload['beta_stage']}")


if __name__ == "__main__":
    main()
