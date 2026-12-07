"""Convert a structured SharpEdge trade card into an Android operator packet.

Input: the ``sharpedge.trade_card.v1`` dict produced by
``scripts/build_fresh_trade_card.py`` (fresh, auto-derived levels).
Output: a ``sharpedge.signal.v1`` packet the cockpit/Glance widget consumes.

Nothing is invented here: every number comes from the card's reference map and
branch plan. A freshly generated pre-open plan is deliberately surfaced as a
non-actionable CAUTION/NEUTRAL read -- the authority stays BLOCKED until the
live monitor confirms a branch.
"""

from __future__ import annotations

from typing import Any

SIGNAL_SCHEMA = "sharpedge.signal.v1"


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def build_signal_from_trade_card(card: dict[str, Any]) -> dict[str, Any]:
    ref = card.get("reference_map", {})
    branches = card.get("branches", {})
    bull = branches.get("bull_repair", {})
    bear = branches.get("bear_continuation", {})

    setup_cards = []
    if bull:
        setup_cards.append(
            {
                "name": "BULL REPAIR",
                "bias": bull.get("bias", "CALLS"),
                "trigger": _num(bull.get("trigger")),
                "invalidation": _num(bull.get("invalidation")),
                "objectives": [_num(x) for x in bull.get("objectives", [])],
                "objective_labels": bull.get("objective_labels", []),
                "conditions": bull.get("conditions", []),
            }
        )
    if bear:
        setup_cards.append(
            {
                "name": "BEAR CONTINUATION",
                "bias": bear.get("bias", "PUTS"),
                "trigger": _num(bear.get("trigger")),
                "invalidation": _num(bear.get("invalidation")),
                "objectives": [_num(x) for x in bear.get("objectives", [])],
                "objective_labels": bear.get("objective_labels", []),
                "conditions": bear.get("conditions", []),
            }
        )

    return {
        "schema": SIGNAL_SCHEMA,
        "symbol": card.get("symbol", "SPY"),
        "generated_at": card.get("generated_at"),
        "as_of_date": card.get("date"),
        "spot": _num(card.get("spot")),
        "day_chg_pct": _num(card.get("day_chg")),
        "reference_levels": {
            "PDH": _num(ref.get("PDH")),
            "PDL": _num(ref.get("PDL")),
            "PDC": _num(ref.get("PDC")),
            "ORH": None,
            "ORL": None,
        },
        "micro": {
            "premarket_high": _num(ref.get("premarket_high")),
            "premarket_low": _num(ref.get("premarket_low")),
            "overnight_balance_high": _num(ref.get("overnight_balance_high")),
            "vwap": _num(ref.get("vwap")),
            "bull_gate": _num(ref.get("bull_gate")),
        },
        "setup_tag": f"Auto gap plan: repair vs continuation ({card.get('date')})",
        "bias": "NEUTRAL",
        "trade_permission": {
            "gate": "CAUTION",
            "score": 0,
            "authority": card.get("authority"),
            "warnings": card.get("stand_down", []),
        },
        "target_plan": {
            "upside": [_num(ref.get("gap_target")), _num(ref.get("upper_target"))],
            "downside": [
                _num(ref.get("downside_intermediate")),
                _num(ref.get("premarket_low")),
            ],
        },
        "setup_cards": setup_cards,
        "source_freshness": {
            "card_state": card.get("card_state"),
            "generated_at": card.get("generated_at"),
            "prior_session_date": ref.get("prior_session_date"),
            "provider": "sharpedge_fresh_trade_card",
        },
        "provenance": {
            "source": "build_fresh_trade_card.assemble_card",
            "derivation": ref.get("derivation", {}),
        },
    }
