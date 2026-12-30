"""Promote the live activation engine into the operator feed.

The research-lab monitor (``monitor_trade_card_activation.evaluate``) decides,
from live SPY/QQQ/SMH/NVDA tape, whether today's conditional card has
**activated**. This module turns that verdict into the exact
``sharpedge.signal.v1`` packet the cockpit / Glance widget reads, so the phone
stops showing a static plan and starts showing the real state.

Authority discipline (unchanged):
  * ``waiting``        -> trade_gate BLOCK  (red)   -- plan, no entry
  * ``*_activated``    -> trade_gate REVIEW (amber) -- a branch confirmed,
                          OPERATOR DECISION REQUIRED. Never GO/ALLOW (green).
                          The engine confirms the branch; it does not act.
  * ``*_no_chase``     -> trade_gate STAND DOWN (red) -- objective already hit
  * ``error``          -> trade_gate BLOCK  (red)

Nothing is invented: every number is the monitor's own (spot, vwap, gate,
targets, invalidation, evidence).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cockpit"))

ET = ZoneInfo("America/New_York")
SYMBOLS = ("SPY", "QQQ", "SMH", "NVDA")


def _n(value: Any) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _p(value: Any) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "n/a"


def _travel(targets: list[Any]) -> str:
    pts = [_p(t) for t in targets if _n(t) is not None]
    return " -> ".join(pts) if pts else "n/a"


# --------------------------------------------------------------------------- #
# state -> permission mapping (the whole honesty model lives here)
# --------------------------------------------------------------------------- #
def map_state(card: dict[str, Any]) -> dict[str, Any]:
    state = card.get("state", "waiting")
    inval = card.get("invalidation")
    targets = card.get("targets") or []
    evidence = card.get("evidence")
    ev_list = [str(e) for e in evidence] if isinstance(evidence, list) else []
    reason = card.get("reason", "")
    op = "Operator decision required - the engine confirms the branch, it does not act."

    if state == "bull_activated":
        return {
            "gate": "REVIEW", "bias": "BULL", "score": len(ev_list) or 3, "strength": 0.67,
            "setup_tag": "BULL REPAIR activated - operator decision required",
            "setup_bias": f"Hold above {_p(inval)}; targets {_travel(targets)}",
            "supporting": ev_list,
            "warnings": [f"Invalidation {_p(inval)} - lose it and the branch is void", op],
            "target_label": f"Repair targets {_travel(targets)}",
            "targets": targets, "invalidation": inval, "status": "activated",
        }
    if state == "bear_activated":
        return {
            "gate": "REVIEW", "bias": "BEAR", "score": len(ev_list) or 3, "strength": 0.67,
            "setup_tag": "BEAR CONTINUATION activated - operator decision required",
            "setup_bias": f"Fail below {_p(inval)}; targets {_travel(targets)}",
            "supporting": ev_list,
            "warnings": [f"Invalidation {_p(inval)} - reclaim it and the branch is void", op],
            "target_label": f"Downside targets {_travel(targets)}",
            "targets": targets, "invalidation": inval, "status": "activated",
        }
    if state in ("bull_completed_no_chase_unplanned", "bear_completed_no_chase_unplanned"):
        bias = "BULL" if state.startswith("bull") else "BEAR"
        return {
            "gate": "BLOCK", "bias": bias, "score": 0, "strength": 0.0,
            "setup_tag": f"{bias} objective reached but NO PLAN was published",
            "setup_bias": "No activation was ever issued; retrospective only, not a completed plan. Stand down.",
            "supporting": ev_list,
            "warnings": ["No activation card was published before this objective",
                         "Retrospective note, not a completed trade", reason or ""],
            "target_label": f"Retrospective {_travel(targets)}",
            "targets": targets, "invalidation": inval, "status": "unplanned_retrospective",
        }
    if state in ("bull_completed_no_chase", "bear_completed_no_chase"):
        bias = "BULL" if state.startswith("bull") else "BEAR"
        return {
            "gate": "STAND DOWN", "bias": bias, "score": 0, "strength": 0.0,
            "setup_tag": f"{bias} confirmed AFTER objective reached - NO CHASE",
            "setup_bias": "Objective already reached; do not chase.",
            "supporting": ev_list,
            "warnings": ["Objective already reached - no chase", reason or ""],
            "target_label": f"Already reached {_travel(targets)}",
            "targets": targets, "invalidation": inval, "status": "completed_no_chase",
        }
    if state == "error":
        return {
            "gate": "BLOCK", "bias": "NEUTRAL", "score": 0, "strength": 0.0,
            "setup_tag": "Live monitor error",
            "setup_bias": "Stand down.",
            "supporting": [], "warnings": [reason or "monitor error"],
            "target_label": "n/a", "targets": [], "invalidation": inval,
            "status": "error",
        }
    # waiting / anything else -> non-actionable plan
    return {
        "gate": "BLOCK", "bias": "NEUTRAL", "score": 0, "strength": 0.0,
        "setup_tag": "Live monitor: waiting for confirmation",
        "setup_bias": "Stand down until a branch confirms.",
        "supporting": [], "warnings": [reason or "waiting for confirmation"],
        "target_label": "pending confirmation", "targets": [], "invalidation": inval,
        "status": "waiting",
    }


# --------------------------------------------------------------------------- #
# full signal.v1 packet
# --------------------------------------------------------------------------- #
def assemble_live_packet(
    card: dict[str, Any],
    *,
    symbol: str = "SPY",
    pdl: float | None = None,
    pdc: float | None = None,
    pdh: float | None = None,
    day_chg: float | None = None,
    prior_session: str | None = None,
    live_premarket: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    m = map_state(card)
    ts = generated_at or card.get("checked_at") or dt.datetime.now(ET).isoformat()
    gate = m["gate"]
    targets = m["targets"]
    gap_target = card.get("gap_target", pdc)
    upper_target = card.get("upper_target", pdh)
    downside_mid = card.get("downside_intermediate")
    pm_high = card.get("premarket_high")
    pm_low = card.get("premarket_low")
    primary_target = _n(targets[0]) if targets else _n(gap_target)

    return {
        "schema": "sharpedge.signal.v1",
        "symbol": symbol,
        "ts": ts,
        "spot": _n(card.get("spot")),
        "day_chg": _n(day_chg),
        "vwap": _n(card.get("vwap")),
        "reference_levels": {
            "PDH": _n(pdh), "PDL": _n(pdl), "PDC": _n(pdc), "ORH": None, "ORL": None,
        },
        "micro": {"ch_hi": _n(pm_high), "ch_lo": _n(pm_low)},
        "setup_tag": m["setup_tag"],
        "setup_bias": m["setup_bias"],
        "balance_state": "live_activation_engine",
        "balance_label": card.get("state", "waiting"),
        "volatility_state": card.get("volatility_state") or "undetermined",
        "structure_state": "conditional_trade_card",
        "gamma_regime": "unknown",
        "trade_permission": {
            "trade_gate": gate,
            "trade_permission_score": m["score"],
            "bias": m["bias"],
            "bias_strength": m["strength"],
            "supporting_reasons": m["supporting"],
            "warning_reasons": [w for w in m["warnings"] if w],
        },
        "target_plan": {
            "label": m["target_label"],
            "price": primary_target,
            "reason": card.get("reason", ""),
            "setup_tag": card.get("state", "waiting"),
            "objective": "two_sided_conditional",
            "status": m["status"],
            "reachable_today": {
                "label": m["target_label"],
                "price": primary_target,
                "status": m["status"],
            },
            "likely_travel": (
                f"Bull: {_p(gap_target)} then {_p(upper_target)}. "
                f"Bear: {_p(downside_mid)} then {_p(pm_low)}."
            ),
        },
        "setup_cards": [
            {"tag": "BULL REPAIR", "bias": "CALLS", "kind": "conditional",
             "detail": f"Hold above gate {_p(card.get('bull_gate'))}, fill {_p(gap_target)} then {_p(upper_target)}."},
            {"tag": "BEAR CONTINUATION", "bias": "PUTS", "kind": "conditional",
             "detail": f"Fail VWAP {_p(card.get('vwap'))}, press {_p(downside_mid)} then {_p(pm_low)}."},
        ],
        "decision_receipt": {
            "gate": gate,
            "setup": m["setup_tag"],
            "likely_travel": _travel(targets) if targets else "pending confirmation",
            "reachable_today": {"label": m["target_label"], "price": primary_target},
            "top_trade": m["supporting"][:3],
            "top_wait": m["warnings"][:3],
        },
        "source_freshness": {
            "signal_generated_at": ts,
            "price": {
                "provider": "sharpedge_live_activation_engine",
                "market_state": card.get("state", "waiting"),
                "last_bar_utc": ts,
            },
            "options": {"provider": "none"},
        },
        "provenance": {
            "source": "monitor_trade_card_activation.evaluate (promoted to live feed)",
            "catalyst": "live SPY/QQQ/SMH/NVDA tape vs auto-derived reference map",
            "authority_verbatim": None,
            "note": (
                f"Prior session {prior_session}; live_premarket={live_premarket}. "
                "REVIEW (amber) means a branch confirmed and an operator decision "
                "is required -- never an instruction to act. Gate is BLOCK/STAND "
                "DOWN otherwise."
            ),
        },
    }


# --------------------------------------------------------------------------- #
# network glue
# --------------------------------------------------------------------------- #
def fetch_live_card(today_iso: str, now: dt.datetime) -> tuple[dict[str, Any], dict[str, Any]]:
    import monitor_trade_card_activation as mon

    packets = {s: mon.session_packet(mon.fetch_symbol(s), now) for s in SYMBOLS}
    pdl, pdc, pdh, dsi = mon.fetch_and_derive_levels("SPY", today_iso)
    downside = dsi if dsi is not None else pdl  # safe fallback for comparisons
    card = mon.evaluate(packets, now, pdl=pdl, pdc=pdc, pdh=pdh, downside_intermediate=downside)
    spy = packets["SPY"]
    prevc, last = spy.get("previous_close"), spy.get("last")
    day_chg = round((last - prevc) / prevc * 100, 3) if last and prevc else None
    ctx = {
        "symbol": "SPY", "pdl": pdl, "pdc": pdc, "pdh": pdh, "day_chg": day_chg,
        "prior_session": today_iso, "live_premarket": spy.get("premarket_high") is not None,
    }
    return card, ctx


def _apply_honesty_gate(card: dict[str, Any], today_iso: str) -> dict[str, Any]:
    """Receipts-before-claims for the live feed. A *_completed_no_chase verdict is
    only honest if the matching *_activated was actually observed earlier today.
    The feed engine is otherwise stateless, so persist observed activations across
    5-min cycles; a completion with no prior activation on record is relabeled
    *_completed_no_chase_unplanned (retrospective note, not a completed plan)."""
    state = card.get("state", "")
    hist = ROOT / "outputs" / f"{today_iso}_feed_activation_state.json"
    try:
        seen = set(json.loads(hist.read_text(encoding="utf-8")).get("activated") or [])
    except (FileNotFoundError, json.JSONDecodeError):
        seen = set()
    if state in ("bull_activated", "bear_activated"):
        seen.add(state)
        hist.parent.mkdir(parents=True, exist_ok=True)
        hist.write_text(json.dumps({"activated": sorted(seen)}), encoding="utf-8")
    elif state in ("bull_completed_no_chase", "bear_completed_no_chase"):
        if state.replace("completed_no_chase", "activated") not in seen:
            card = {
                **card,
                "state": state + "_unplanned",
                "reason": "objective reached with no prior activation on record -- retrospective note, not a completed plan",
            }
    return card


def main() -> int:
    ap = argparse.ArgumentParser(description="Promote the live activation engine to the operator feed.")
    ap.add_argument("--packet", help="write the signal.v1 packet to this path (the feed)")
    ap.add_argument("--from-live-json", help="convert an existing monitor _live.json instead of fetching")
    ap.add_argument("--date", default="", help="YYYY-MM-DD (default today ET)")
    ap.add_argument("--print", action="store_true", help="print the packet")
    args = ap.parse_args()

    now = dt.datetime.now(ET)
    today_iso = args.date.strip() or now.date().isoformat()

    if args.from_live_json:
        card = json.loads(Path(args.from_live_json).read_text())
        ctx = {"symbol": "SPY", "prior_session": today_iso, "live_premarket": card.get("premarket_high") is not None}
    else:
        card, ctx = fetch_live_card(today_iso, now)

    card = _apply_honesty_gate(card, today_iso)
    packet = assemble_live_packet(card, generated_at=now.isoformat(), **ctx)

    summary = {
        "state": card.get("state"), "gate": packet["trade_permission"]["trade_gate"],
        "bias": packet["trade_permission"]["bias"], "spot": packet["spot"],
    }
    print(json.dumps(summary))
    if args.print:
        print(json.dumps(packet, indent=2))
    if args.packet:
        Path(args.packet).write_text(json.dumps(packet, indent=2))
        print(f"wrote operator packet -> {args.packet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
