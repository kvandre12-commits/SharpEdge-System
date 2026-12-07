"""Convert a structured SharpEdge trade card into an Android operator packet.

Input: the ``sharpedge.trade_card.v1`` dict produced by
``scripts/build_fresh_trade_card.py`` (fresh, auto-derived levels).
Output: a ``sharpedge.signal.v1`` packet matching the exact field contract the
cockpit / Glance widget consumes (see phone_companion/export_signal_to_android_
viewer.py): ts, micro.ch_hi/ch_lo, trade_permission.trade_gate, decision_
receipt, source_freshness, provenance, etc.

Nothing is invented: every number comes from the card's reference map and
branch plan. A freshly generated pre-confirmation plan is deliberately
non-actionable -- trade_gate BLOCK / bias NEUTRAL / score 0 -- until the live
monitor confirms a branch.
"""

from __future__ import annotations

from typing import Any


def _n(value: Any) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _p(value: Any) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "n/a"


def build_signal_from_trade_card(card: dict[str, Any]) -> dict[str, Any]:
    ref = card.get("reference_map", {})
    branches = card.get("branches", {})
    bull = branches.get("bull_repair", {})
    bear = branches.get("bear_continuation", {})
    standdown = card.get("stand_down", [])

    pdh, pdl, pdc = ref.get("PDH"), ref.get("PDL"), ref.get("PDC")
    bull_gate = ref.get("bull_gate")
    gap_target = ref.get("gap_target")
    upper_target = ref.get("upper_target")
    downside_mid = ref.get("downside_intermediate")
    premarket_high = ref.get("premarket_high")
    premarket_low = ref.get("premarket_low")
    gate = "BLOCK"  # authority is BLOCKED pending confirmation
    ts = card.get("generated_at")
    date = card.get("date")

    bull_detail = "; ".join(bull.get("conditions", [])) or "Pending."
    bear_detail = "; ".join(bear.get("conditions", [])) or "Pending."

    return {
        "schema": "sharpedge.signal.v1",
        "symbol": card.get("symbol", "SPY"),
        "ts": ts,
        "spot": _n(card.get("spot")),
        "day_chg": _n(card.get("day_chg")),
        "vwap": _n(ref.get("vwap")),
        "reference_levels": {
            "PDH": _n(pdh),
            "PDL": _n(pdl),
            "PDC": _n(pdc),
            "ORH": None,
            "ORL": None,
        },
        "micro": {"ch_hi": _n(premarket_high), "ch_lo": _n(premarket_low)},
        "setup_tag": f"Auto gap plan: repair vs continuation ({date})",
        "setup_bias": "Stand down until a branch confirms",
        "balance_state": "auto_reference_map",
        "balance_label": (
            "pre-confirmation plan"
            if ref.get("live_premarket")
            else "pre-confirmation plan (no live premarket yet)"
        ),
        "volatility_state": "undetermined",
        "structure_state": "gap_reference_plan",
        "gamma_regime": "unknown",
        "trade_permission": {
            "trade_gate": gate,
            "trade_permission_score": 0,
            "bias": "NEUTRAL",
            "bias_strength": 0.0,
            "supporting_reasons": [
                f"Bull gate (reclaim) {_p(bull_gate)}",
                f"Gap-fill objective {_p(gap_target)}",
                f"Upper objective {_p(upper_target)}",
            ],
            "warning_reasons": standdown,
        },
        "target_plan": {
            "label": f"Gap fill {_p(gap_target)}",
            "price": _n(gap_target),
            "reason": "Repair branch fills toward prior close before trend resolves.",
            "setup_tag": "gap_fill",
            "objective": "two_sided_conditional",
            "status": "pending_confirmation",
            "reachable_today": {
                "label": "Gap fill (PDC)",
                "price": _n(gap_target),
                "status": "pending",
            },
            "likely_travel": (
                f"Bull: {_p(gap_target)} then {_p(upper_target)}. "
                f"Bear: {_p(downside_mid)} then {_p(premarket_low)}."
            ),
        },
        "setup_cards": [
            {"tag": "BULL REPAIR", "bias": "CALLS", "kind": "conditional", "detail": bull_detail},
            {"tag": "BEAR CONTINUATION", "bias": "PUTS", "kind": "conditional", "detail": bear_detail},
        ],
        "decision_receipt": {
            "gate": gate,
            "setup": "Auto repair vs continuation plan",
            "likely_travel": (
                f"Bull {_p(gap_target)}->{_p(upper_target)} / "
                f"Bear {_p(downside_mid)}->{_p(premarket_low)}"
            ),
            "reachable_today": {"label": "Gap fill", "price": _n(gap_target)},
            "top_trade": bull.get("conditions", [])[:3],
            "top_wait": standdown[:3],
        },
        "source_freshness": {
            "signal_generated_at": ts,
            "price": {
                "provider": "sharpedge_fresh_trade_card",
                "market_state": card.get("card_state"),
                "last_bar_utc": ts,
            },
            "options": {"provider": "none"},
        },
        "provenance": {
            "source": "build_fresh_trade_card.assemble_card (auto-derived)",
            "catalyst": "auto-derived reference map (no external catalyst tag)",
            "authority_verbatim": card.get("authority"),
            "note": (
                "Levels derived from data, nothing invented. "
                f"Prior session {ref.get('prior_session_date')}; "
                f"live_premarket={ref.get('live_premarket')}. "
                "Gate BLOCK until the live monitor confirms a branch."
            ),
        },
    }
