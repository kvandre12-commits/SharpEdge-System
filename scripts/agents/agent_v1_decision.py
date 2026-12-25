#!/usr/bin/env python3
"""Emit SharpEdge Agentic AI v1.0 final decision contract.

This is not a trade executor. It is a safety-oriented contract builder that
normalizes the final pipeline state into explicit permissions, blockers,
freshness checks, and artifact references.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("SPY_DB_PATH", "data/spy_truth.db"))
SYMBOL = os.getenv("SYMBOL", "SPY").upper()
try:
    from scripts.agents.paths import outputs_dir as _outputs_dir
except ModuleNotFoundError:  # loose-script execution
    from paths import outputs_dir as _outputs_dir
OUTDIR = _outputs_dir()  # portable: SHARPEDGE_HOME-aware (paths.py); legacy CWD form preserved when unset+derived-clean

CONTROLLER_JSON = OUTDIR / "agent_controller_decision.json"
MONITOR_JSON = OUTDIR / "robinhood_fvg_monitor.json"
HEALTH_WARNINGS = OUTDIR / "health" / "warnings.log"
OUT_JSON = OUTDIR / "agent_v1_decision.json"
OUT_TXT = OUTDIR / "agent_v1_decision.txt"

# Governance floors/ceilings: environment may tighten gates, never weaken them.
_FLOOR_MAX_CURRENT_AGE_DAYS = 3
_FLOOR_MAX_OPTIONS_AGE_DAYS = 7
_FLOOR_MIN_STANDARD_SAMPLE_N = 30


def _blocking_root_causes(reasons, controller_decision, monitor_decision):
    """Epistemic-v2 root-cause map: one cause, one vote (V1).

    controller_hold fires because the controller holds on ANY risk flag,
    prominently monitor_no_trade — counting both double-counts one
    observation (audit D4, runtime probe A2). low_sample is flag-only
    post-V4 and therefore never a hard vote.
    """
    rc = {}
    for r in reasons:
        if r.startswith("controller_") and monitor_decision != "watch":
            rc[r] = "monitor_no_trade"
        elif r == "stale_or_missing_inputs":
            rc[r] = "frozen_pipeline"
        elif r.startswith("monitor_"):
            rc[r] = "monitor_no_trade"
        elif r.startswith("risk_state_"):
            rc[r] = "risk_layer"
        elif r in ("database_missing", "pipeline_warnings_present"):
            rc[r] = "pipeline_integrity"
        else:
            rc[r] = r
    return rc
try:
    _env_max_current = int(os.getenv("AGENT_V1_MAX_CURRENT_AGE_DAYS", str(_FLOOR_MAX_CURRENT_AGE_DAYS)))
except ValueError:
    _env_max_current = _FLOOR_MAX_CURRENT_AGE_DAYS
try:
    _env_max_options = int(os.getenv("AGENT_V1_MAX_OPTIONS_AGE_DAYS", str(_FLOOR_MAX_OPTIONS_AGE_DAYS)))
except ValueError:
    _env_max_options = _FLOOR_MAX_OPTIONS_AGE_DAYS
try:
    _env_min_sample = int(os.getenv("AGENT_V1_MIN_STANDARD_SAMPLE_N", str(_FLOOR_MIN_STANDARD_SAMPLE_N)))
except ValueError:
    _env_min_sample = _FLOOR_MIN_STANDARD_SAMPLE_N
MAX_CURRENT_AGE_DAYS = min(_env_max_current, _FLOOR_MAX_CURRENT_AGE_DAYS)
MAX_OPTIONS_AGE_DAYS = min(_env_max_options, _FLOOR_MAX_OPTIONS_AGE_DAYS)
MIN_STANDARD_SAMPLE_N = max(_env_min_sample, _FLOOR_MIN_STANDARD_SAMPLE_N)


def utc_now() -> datetime:
    return datetime.now(UTC)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def read_warnings() -> list[str]:
    if not HEALTH_WARNINGS.exists():
        return []
    return [
        line.strip()
        for line in HEALTH_WARNINGS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def monitor_bridge_status(monitor: dict[str, Any]) -> dict[str, Any]:
    handoff = monitor.get("robinhood_mcp_handoff", {})
    bridge = handoff.get("bridge_status", {})
    if not isinstance(bridge, dict) or not bridge:
        return {
            "available": False,
            "status": "legacy_unknown",
            "fallback_mode": handoff.get("fallback_mode", "artifact_only_manual_review"),
        }
    return {
        "available": bool(bridge.get("available")),
        "status": str(bridge.get("status", "unknown")),
        "fallback_mode": str(
            handoff.get("fallback_mode")
            or bridge.get("fallback_mode")
            or "artifact_only_manual_review"
        ),
    }


def parse_date(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def age_days(value: Any) -> int | None:
    parsed = parse_date(value)
    if parsed is None:
        return None
    return (utc_now().date() - parsed).days


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def table_exists(con: sqlite3.Connection, table: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def fetch_latest(con: sqlite3.Connection, table: str, query: str) -> dict[str, Any]:
    if not table_exists(con, table):
        return {}
    con.row_factory = sqlite3.Row
    row = con.execute(query, (SYMBOL,)).fetchone()
    return dict(row) if row else {}


def db_context() -> dict[str, Any]:
    if not DB_PATH.exists():
        return {"db_present": False}
    con = sqlite3.connect(DB_PATH)
    try:
        return {
            "db_present": True,
            "risk": fetch_latest(
                con,
                "risk_decision_layer",
                """
                SELECT * FROM risk_decision_layer
                WHERE symbol = ?
                ORDER BY date DESC, decision_ts DESC
                LIMIT 1
                """,
            ),
            "signal": fetch_latest(
                con,
                "signals_daily",
                """
                SELECT * FROM signals_daily
                WHERE symbol = ?
                ORDER BY date DESC
                LIMIT 1
                """,
            ),
            "regime": fetch_latest(
                con,
                "regime_daily",
                """
                SELECT * FROM regime_daily
                WHERE symbol = ?
                ORDER BY date DESC
                LIMIT 1
                """,
            ),
            "options": fetch_latest(
                con,
                "options_positioning_metrics",
                """
                SELECT * FROM options_positioning_metrics
                WHERE underlying = ?
                ORDER BY session_date DESC, snapshot_ts DESC
                LIMIT 1
                """,
            ),
        }
    finally:
        con.close()


def input_freshness(
    monitor: dict[str, Any], context: dict[str, Any]
) -> list[dict[str, Any]]:
    inputs = [
        (
            "monitor_gap",
            monitor.get("latest_gap_event", {}).get("session_date"),
            MAX_CURRENT_AGE_DAYS,
            "artifact",
            str(MONITOR_JSON),
        ),
        (
            "risk_layer",
            context.get("risk", {}).get("date"),
            MAX_CURRENT_AGE_DAYS,
            "sqlite",
            f"{DB_PATH}:risk_decision_layer",
        ),
        (
            "signal",
            context.get("signal", {}).get("date"),
            MAX_CURRENT_AGE_DAYS,
            "sqlite",
            f"{DB_PATH}:signals_daily",
        ),
        (
            "regime",
            context.get("regime", {}).get("date"),
            MAX_CURRENT_AGE_DAYS,
            "sqlite",
            f"{DB_PATH}:regime_daily",
        ),
        (
            "options_positioning",
            context.get("options", {}).get("session_date"),
            MAX_OPTIONS_AGE_DAYS,
            "sqlite",
            f"{DB_PATH}:options_positioning_metrics",
        ),
    ]
    assessments: list[dict[str, Any]] = []
    for name, value, max_age, source_kind, source_ref in inputs:
        age = age_days(value)
        status = "current"
        reason = None
        if age is None:
            status = "missing_or_invalid"
            reason = "missing_or_invalid_date"
        elif age < 0:
            status = "future_dated"
            reason = "future_dated_input"
        elif age > max_age:
            status = "stale"
            reason = "age_exceeds_threshold"
        assessment = {
            "input": name,
            "status": status,
            "date": value,
            "age_days": age,
            "max_age_days": max_age,
            "source_kind": source_kind,
            "source_ref": source_ref,
        }
        if reason:
            assessment["reason"] = reason
        assessments.append(assessment)
    return assessments


def stale_inputs(
    monitor: dict[str, Any], context: dict[str, Any]
) -> list[dict[str, Any]]:
    return [
        item
        for item in input_freshness(monitor, context)
        if item["status"] != "current"
    ]


def freshness_tier(item: dict[str, Any]) -> str:
    """Classify a freshness input as live-hard vs daily-research advisory.

    The monitoring inputs below are daily research artifacts. Their staleness
    degrades research context; it must never be reported as a live-feed
    failure. Live price/options/gamma freshness is owned by the cockpit
    market-data guard (trade_permission). No input here is live-hard.
    """
    return "daily_research_advisory"


def build_contract() -> dict[str, Any]:
    controller = read_json(CONTROLLER_JSON)
    monitor = read_json(MONITOR_JSON)
    context = db_context()
    warnings = read_warnings()
    risk = context.get("risk", {}) or {}
    bridge = monitor_bridge_status(monitor)

    blocking_reasons: list[str] = []
    risk_flags: list[str] = []

    if not context.get("db_present"):
        blocking_reasons.append("database_missing")

    if warnings:
        blocking_reasons.append("pipeline_warnings_present")
        risk_flags.append("pipeline_warnings_present")

    if not bridge["available"]:
        risk_flags.append("broker_integration_unavailable")

    monitor_decision = str(monitor.get("decision", "missing")).lower()
    if monitor_decision != "watch":
        blocking_reasons.append(f"monitor_{monitor_decision}")
        risk_flags.append("monitor_blocks_trade")

    controller_decision = str(controller.get("decision", "missing")).lower()
    if controller_decision != "post":
        blocking_reasons.append(f"controller_{controller_decision}")

    deployment_state = str(risk.get("deployment_state", "missing")).upper()
    if deployment_state in {"NO_TRADE", "WATCH", "MISSING"}:
        blocking_reasons.append(f"risk_state_{deployment_state.lower()}")
        risk_flags.append("risk_layer_blocks_trade")

    sample_n = as_int(risk.get("sample_n"))
    if sample_n < MIN_STANDARD_SAMPLE_N:
        # Epistemic-v2 (V4): sample floor is a TIER, not a veto. The hard-30
        # blocker was structurally unreachable (max bucket n=16 over 167
        # buckets) — a permanent fixture masquerading as discipline
        # (epistemic_audit_2026-12-24 §3). Floor constant retained (S1
        # safeguard: env cannot weaken below 30); consequence demoted to
        # risk_flag + PROBE sizing context. trade_edge still requires
        # STANDARD/AGGRESSIVE deployment_state, so low-n cannot mint trust.
        risk_flags.append("low_sample")

    freshness_inputs = input_freshness(monitor, context)
    for item in freshness_inputs:
        item["tier"] = freshness_tier(item)
    stale = [item for item in freshness_inputs if item["status"] != "current"]
    if stale:
        blocking_reasons.append("stale_or_missing_inputs")
        risk_flags.append("freshness_gate_failed")

    trade_edge_confidence = 0.0
    if monitor_decision == "watch" and deployment_state in {"STANDARD", "AGGRESSIVE"}:
        trade_edge_confidence = min(1.0, as_float(risk.get("deployment_confidence")))

    evidence_quality = as_float(controller.get("confidence"))
    broker_allowed = False
    trade_allowed = not blocking_reasons and trade_edge_confidence >= 0.55
    max_risk = as_float(risk.get("capital_risk_pct")) if trade_allowed else 0.0
    broker_read_allowed = bridge["available"]
    monitoring_only_allowed = (
        broker_read_allowed
        and monitor_decision in {"watch", "no_trade"}
        and not warnings
    )

    decision = "hold"
    required_human_action = "none"
    if trade_allowed:
        decision = "operator_confirm_required"
        required_human_action = "confirm_order"
        broker_allowed = False
    elif monitoring_only_allowed:
        decision = "monitor"

    return {
        "schema_version": "agentic_ai_v1.0",
        "governance_policy": __import__("scripts.agents.governance_policy", fromlist=["policy_binding"]).policy_binding(),
        "created_ts": utc_now().isoformat(),
        "symbol": SYMBOL,
        "decision": decision,
        "trade_allowed": trade_allowed,
        "broker_order_allowed": broker_allowed,
        "mode": "dry_run_safety_contract",
        "monitoring_mode": bridge["fallback_mode"],
        "broker_integration_status": bridge["status"],
        "confidence_evidence_quality": round(evidence_quality, 4),
        "confidence_trade_edge": round(trade_edge_confidence, 4),
        "risk_state": deployment_state,
        "max_capital_risk_pct": max_risk,
        "blocking_reasons": sorted(set(blocking_reasons)),
        # Epistemic-v2 (V1): root-cause dedup sidecar. controller_hold is
        # DERIVED from monitor_no_trade (controller_agent: any monitor
        # risk_flag => hold) — same cause must cast ONE vote, not two.
        # stale_or_missing_inputs + sample floor share the frozen-pipeline
        # root; sample is now flag-only (V4) so it casts no hard vote.
        "blocking_root_causes": _blocking_root_causes(blocking_reasons, controller_decision, monitor_decision),
        "risk_flags": sorted(set(risk_flags)),
        "required_human_action": required_human_action,
        "freshness": {
            "status": "blocked" if stale else "current",
            "evaluated_at": utc_now().isoformat(),
            "max_current_age_days": MAX_CURRENT_AGE_DAYS,
            "max_options_age_days": MAX_OPTIONS_AGE_DAYS,
            "inputs": freshness_inputs,
            "stale_inputs": stale,
        },
        "source_decisions": {
            "controller_decision": controller_decision,
            "monitor_decision": monitor_decision,
            "risk_deployment_state": deployment_state,
            "risk_sample_n": sample_n,
        },
        "permissions": {
            "read_market_data": True,
            "read_account_status": broker_read_allowed,
            "read_positions": broker_read_allowed,
            "read_option_chain": broker_read_allowed,
            "monitor_quotes": broker_read_allowed,
            "place_order": False,
            "replace_order": False,
            "cancel_order_without_operator_confirmation": False,
        },
    }


def render_text(contract: dict[str, Any]) -> str:
    stale = contract["freshness"]["stale_inputs"]
    return (
        "\n".join(
            [
                "SHARPEDGE AGENTIC AI V1 DECISION",
                f"Created: {contract['created_ts']}",
                f"Symbol: {contract['symbol']}",
                f"Decision: {contract['decision']}",
                f"Trade allowed: {contract['trade_allowed']}",
                f"Broker order allowed: {contract['broker_order_allowed']}",
                f"Risk state: {contract['risk_state']}",
                f"Max capital risk pct: {contract['max_capital_risk_pct']}",
                f"Evidence quality: {contract['confidence_evidence_quality']}",
                f"Trade edge confidence: {contract['confidence_trade_edge']}",
                f"Blocking reasons: {', '.join(contract['blocking_reasons']) or 'none'}",
                f"Risk flags: {', '.join(contract['risk_flags']) or 'none'}",
                f"Stale inputs: {len(stale)}",
                "Orders remain blocked unless an operator manually confirms outside this contract.",
            ]
        )
        + "\n"
    )


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    contract = build_contract()
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.agents.settlement import settle_artifact

    settle_artifact(OUT_JSON, json.dumps(contract, indent=2, sort_keys=True))
    settle_artifact(OUT_TXT, render_text(contract))
    print(json.dumps(contract, indent=2, sort_keys=True))
    print(f"agent_v1_decision={contract['decision']}")


if __name__ == "__main__":
    main()
