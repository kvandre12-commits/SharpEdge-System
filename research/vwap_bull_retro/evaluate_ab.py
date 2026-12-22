#!/usr/bin/env python3
"""ISOLATED A/B evaluation: structural-gate bull (Rule A) vs SPY-VWAP bull (Rule B).

Read-only. Imports the REAL frozen spine for Rule A (byte-for-byte production
logic) and the research VWAP-bull variant for Rule B. BOTH rules are settled
through the SAME downstream guards:
  * the spine's own ``evaluate`` no-chase target logic (inside each evaluator),
  * the spine's own ``_invalidation_tap`` (pre-committed invalidation / thesis
    death), applied identically to each rule's activation card.

Metrics per rule, per session:
  * confirmation latency (s from 09:30 to first activation, per side)
  * false confirmations (activation whose pre-committed invalidation is crossed)
  * invalidations (same guard; counted)
  * missed opportunities (target reached intraday, that side never activated)
  * target-before-confirmation (no-chase states)
  * MFE / MAE (max favourable / adverse excursion after entry, thesis-directional)

No look-ahead: rows truncated to ``time <= now`` before features each minute.
Writes ONLY under research/vwap_bull_retro/results/. Sends nothing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
LAB_DIR = Path(__file__).resolve().parent
RESULTS_DIR = LAB_DIR / "results"
SCRIPTS_DIR = LAB_DIR.parents[1] / "scripts"
EXPECTED_SPINE_SHA256 = "352b87631905a8b9eb6a80669ea3638b1ce89c58e5857d6e2db85ee63479be7d"
TARGET_SAMPLE = 30

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import monitor_trade_card_activation as canonical  # noqa: E402  (frozen spine, Rule A + shared guard)

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))
from replay_vwap_bull_variant import evaluate_vwap_bull  # noqa: E402  (legacy Rule B, validation only)
from rule_b_symmetric import evaluate_symmetric_vwap, rule_b_definition_hash  # noqa: E402  (Rule B-prime, frozen)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ts(value: Any) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(str(value))
    return parsed.replace(tzinfo=ET) if parsed.tzinfo is None else parsed.astimezone(ET)


def load_tape(tape_path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(tape_path.read_text(encoding="utf-8"))
    sources: dict[str, dict[str, Any]] = {}
    for symbol, packet in payload["symbols"].items():
        rows = [{"time": _ts(r["time"]), "high": float(r["high"]), "low": float(r["low"]),
                 "close": float(r["close"]), "volume": float(r.get("volume") or 0)}
                for r in packet["rows"]]
        sources[symbol] = {"symbol": packet.get("symbol", symbol),
                           "previous_close": float(packet.get("previous_close") or 0), "rows": rows}
    return sources, payload


def packet_at(source: dict[str, Any], now: dt.datetime) -> dict[str, Any]:
    rows = [r for r in source["rows"] if r["time"].date() == now.date() and r["time"] <= now]
    return canonical.session_packet(
        {"symbol": source["symbol"], "previous_close": source["previous_close"], "rows": rows}, now)


def minute_range(session: dt.date) -> list[dt.datetime]:
    start = dt.datetime.combine(session, dt.time(9, 40, 47), ET)
    end = dt.datetime.combine(session, dt.time(16, 5, 47), ET)
    count = int((end - start).total_seconds() // 60)
    return [start + dt.timedelta(minutes=i) for i in range(count + 1)]


def _mfe_mae(spy_rows, entry_time: dt.datetime, entry: float, side: str) -> dict[str, Any]:
    after = [r for r in spy_rows if r["time"] >= entry_time and r["time"].date() == entry_time.date()]
    if not after or not entry:
        return {"mfe_pts": None, "mae_pts": None, "mfe_pct": None, "mae_pct": None, "bars_after": 0}
    hi = max(r["high"] for r in after)
    lo = min(r["low"] for r in after)
    if side == "bull":
        mfe, mae = hi - entry, lo - entry
    else:
        mfe, mae = entry - lo, entry - hi
    return {"mfe_pts": round(mfe, 4), "mae_pts": round(mae, 4),
            "mfe_pct": round(mfe / entry * 100, 4), "mae_pct": round(mae / entry * 100, 4),
            "bars_after": len(after)}


COST_ASSUMPTIONS = {"slippage_per_share_per_side": 0.01, "ticket_round_trip": 0.50,
                    "reference_shares": 10,
                    "drag_pts_per_activation": (2 * 0.01 * 10 + 0.50) / 10}  # $0.07/share


def classify_regime(spy_rows, session):
    reg = [r for r in spy_rows if r["time"].date() == session and dt.time(9, 30) <= r["time"].time() <= dt.time(16, 0)]
    if len(reg) < 2:
        return {"label": "ranging", "day_return_pct": None, "basis": "insufficient regular rows"}
    day_pct = (reg[-1]["close"] / reg[0]["close"] - 1) * 100 if reg[0]["close"] else 0.0
    label = "bullish" if day_pct >= 0.30 else ("bearish" if day_pct <= -0.30 else "ranging")
    return {"label": label, "day_return_pct": round(day_pct, 4), "basis": "first->last regular close, frozen ±0.30% bands"}


def _distances(entry):
    spot, inv, targets = entry.get("spot"), entry.get("invalidation"), entry.get("targets") or []
    def d(level):
        return None if (spot is None or level is None) else round(abs(level - spot), 4)
    return {"invalidation_pts": d(inv),
            "invalidation_pct": (round(abs(inv - spot) / spot * 100, 4) if (spot and inv is not None) else None),
            "target1_pts": d(targets[0] if targets else None),
            "target2_pts": d(targets[1] if len(targets) > 1 else None)}


def run_rule(evaluator: Callable, sources, session, *, pdl, pdc, pdh, downside_intermediate) -> dict[str, Any]:
    state: dict[str, Any] = {"notified_states": [], "activations": {}}
    open_dt = dt.datetime.combine(session, dt.time(9, 30), ET)
    events: list[dict[str, Any]] = []
    entries: dict[str, dict[str, Any]] = {}
    no_chase: dict[str, bool] = {}
    reached = {"pdc": False, "pdh": False, "down": False, "pm_low": False}
    spot_hi = spot_lo = None
    pm_low_level = None

    for now in minute_range(session):
        packets = {sym: packet_at(src, now) for sym, src in sources.items()}
        spy = packets["SPY"]
        if not spy["regular_5m"]:
            continue
        if pm_low_level is None:
            pm_low_level = spy.get("premarket_low")
        spot = spy.get("last")
        if spot is not None:
            spot_hi = spot if spot_hi is None else max(spot_hi, spot)
            spot_lo = spot if spot_lo is None else min(spot_lo, spot)
            reached["pdc"] = reached["pdc"] or spot >= pdc
            reached["pdh"] = reached["pdh"] or spot >= pdh
            reached["down"] = reached["down"] or spot <= downside_intermediate
            if pm_low_level is not None:
                reached["pm_low"] = reached["pm_low"] or spot <= pm_low_level

        card = evaluator(packets, now, pdl=pdl, pdc=pdc, pdh=pdh, downside_intermediate=downside_intermediate)
        st = card.get("state")
        notified = set(state["notified_states"])

        for side in ("bull", "bear"):
            if st == f"{side}_activated" and f"{side}_activated" not in notified:
                state["activations"][side] = card
                state["last_notification"] = card
                notified.add(f"{side}_activated")
                state["notified_states"] = sorted(notified)
                entries[side] = {"time": now, "spot": spot, "invalidation": card.get("invalidation"),
                                 "targets": card.get("targets") or [],
                                 "latency_s": int((now - open_dt).total_seconds())}
                events.append({"time": now.isoformat(), "state": f"{side}_activated", "spot": spot,
                               "invalidation": card.get("invalidation")})
            if st == f"{side}_completed_no_chase":
                no_chase[side] = True

        # SHARED downstream guard: real frozen invalidation tap, identical for both rules.
        tap = canonical._invalidation_tap(card, state)
        if tap is not None and tap["state"] not in notified:
            notified.add(tap["state"])
            state["notified_states"] = sorted(notified)
            events.append({"time": now.isoformat(), "state": tap["state"], "spot": tap.get("spot"),
                           "invalidation": tap.get("invalidation")})

    spy_rows = sources["SPY"]["rows"]
    per_side = {}
    for side in ("bull", "bear"):
        activated = side in entries
        invalidated = f"{side}_invalidated" in state["notified_states"]
        mfe_mae = _mfe_mae(spy_rows, entries[side]["time"], entries[side]["spot"], side) if activated else None
        if side == "bull":
            tgt_reached = reached["pdc"] or reached["pdh"]
        else:
            tgt_reached = reached["down"] or reached["pm_low"]
        # outcome class: first-touch order over remainder of session
        outcome_class = "abstained"
        if activated:
            after_rows = [r for r in spy_rows if r["time"] >= entries[side]["time"] and r["time"].date() == session]
            tgt = (entries[side].get("targets") or [None])[0]
            inv_lvl = entries[side]["invalidation"]
            t_hit = i_hit = None
            for r in after_rows:
                if t_hit is None and tgt is not None and ((side == "bull" and r["high"] >= tgt) or (side == "bear" and r["low"] <= tgt)):
                    t_hit = r["time"]
                if i_hit is None and inv_lvl is not None and ((side == "bull" and r["low"] < inv_lvl) or (side == "bear" and r["high"] > inv_lvl)):
                    i_hit = r["time"]
            if t_hit is not None and i_hit is not None:
                outcome_class = "both-hit-target-first" if t_hit <= i_hit else "both-hit-invalidation-first"
            elif t_hit is not None:
                outcome_class = "target-first"
            elif i_hit is not None:
                outcome_class = "invalidation-first"
            else:
                outcome_class = "neither"
        per_side[side] = {
            "activated": activated,
            "abstained": not activated,
            "confirmation_latency_s": entries[side]["latency_s"] if activated else None,
            "confirmation_time": entries[side]["time"].isoformat() if activated else None,
            "entry_spot": entries[side]["spot"] if activated else None,
            "invalidation_level": entries[side]["invalidation"] if activated else None,
            "targets": entries[side].get("targets") if activated else None,
            "distances": _distances(entries[side]) if activated else None,
            "outcome_class": outcome_class,
            "false_confirmation": bool(activated and invalidated),
            "invalidated": invalidated,
            "target_before_confirmation": bool(no_chase.get(side)),
            "missed_opportunity": bool(tgt_reached and not activated and not no_chase.get(side)),
            "mfe": mfe_mae,
            "cost_assumption_pts": COST_ASSUMPTIONS["drag_pts_per_activation"] if activated else 0.0,
        }
    return {"events": events, "notified_states": state["notified_states"],
            "per_side": per_side,
            "session_spot_range": {"low": spot_lo, "high": spot_hi}}


def evaluate_session(tape_path: Path, levels_path: Path, out_dir: Path) -> dict[str, Any]:
    sources, tape = load_tape(tape_path)
    session = dt.date.fromisoformat(tape["session"])
    levels_doc = json.loads(levels_path.read_text(encoding="utf-8"))
    kw = {k: float(levels_doc[k]) for k in ("pdl", "pdc", "pdh", "downside_intermediate")}
    spine_hash = file_hash(Path(canonical.__file__))

    rule_a = run_rule(canonical.evaluate, sources, session, **kw)
    rule_b = run_rule(evaluate_symmetric_vwap, sources, session, **kw)

    regime = classify_regime(sources["SPY"]["rows"], session)
    acts_a = {s for s in ("bull", "bear") if rule_a["per_side"][s]["activated"]}
    acts_b = {s for s in ("bull", "bear") if rule_b["per_side"][s]["activated"]}
    contradictory = (("bull" in acts_a and "bear" in acts_b) or ("bear" in acts_a and "bull" in acts_b)
                     or any(rule_b["per_side"][s]["false_confirmation"] for s in ("bull", "bear")))
    report = {
        "schema": "sharpedge.vwap_bull_ab.v2-prospective",
        "regime": regime,
        "cost_assumptions": COST_ASSUMPTIONS,
        "contradictory_signals": bool(contradictory),
        "rule_definitions": {
            "rule_a": "frozen spine evaluate() sha256 " + spine_hash,
            "rule_b_prime": "symmetric two-close VWAP sha256 " + rule_b_definition_hash(),
            "protocol": "PROSPECTIVE_PROTOCOL_FROZEN.md (2026-12-18)",
        },
        "session": tape["session"],
        "integrity": {
            "canonical_spine_sha256": spine_hash,
            "spine_untouched": spine_hash == EXPECTED_SPINE_SHA256,
            "shared_downstream_guard": "canonical._invalidation_tap (both rules)",
            "look_ahead": "prevented (rows truncated to time<=now)",
            "notifications_sent": 0, "broker_actions": 0, "production_state_writes": 0,
        },
        "data_provenance": {
            "tape_file": tape_path.name,
            "tape_sha256": file_hash(tape_path),
            "session_complete": tape.get("missing_data_flags", {}).get("session_complete"),
            "levels_file": str(levels_path.name),
        },
        "levels": kw,
        "rule_a_structural_gate": rule_a,
        "rule_b_symmetric_vwap": rule_b,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tape['session']}.ab.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def aggregate(results_dir: Path) -> dict[str, Any]:
    files = sorted(results_dir.glob("*.ab.json"))
    sessions = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    complete = [s for s in sessions if s.get("data_provenance", {}).get("session_complete")]

    def side_stats(rule_key: str, side: str) -> dict[str, Any]:
        rows = [s[rule_key]["per_side"][side] for s in complete]
        acts = [r for r in rows if r["activated"]]
        lat = [r["confirmation_latency_s"] for r in acts if r["confirmation_latency_s"] is not None]
        mfe = [r["mfe"]["mfe_pct"] for r in acts if r.get("mfe") and r["mfe"]["mfe_pct"] is not None]
        mae = [r["mfe"]["mae_pct"] for r in acts if r.get("mfe") and r["mfe"]["mae_pct"] is not None]
        return {
            "activations": len(acts),
            "false_confirmations": sum(r["false_confirmation"] for r in rows),
            "invalidations": sum(r["invalidated"] for r in rows),
            "missed_opportunities": sum(r["missed_opportunity"] for r in rows),
            "target_before_confirmation": sum(r["target_before_confirmation"] for r in rows),
            "mean_latency_s": round(sum(lat) / len(lat), 1) if lat else None,
            "mean_mfe_pct": round(sum(mfe) / len(mfe), 4) if mfe else None,
            "mean_mae_pct": round(sum(mae) / len(mae), 4) if mae else None,
        }

    n = len(complete)
    bullish_n = sum(1 for s in complete if s.get("regime", {}).get("label") == "bullish")
    by_regime = {}
    for label in ("bullish", "bearish", "ranging"):
        subset = [s for s in complete if s.get("regime", {}).get("label") == label]
        by_regime[label] = {"sessions": len(subset),
            "rule_a_activations": {side: side_stats.__wrapped__ if False else sum(s["rule_a_structural_gate"]["per_side"][side]["activated"] for s in subset) for side in ("bull", "bear")},
            "rule_b_activations": {side: sum(s["rule_b_symmetric_vwap"]["per_side"][side]["activated"] for s in subset) for side in ("bull", "bear")}}
    gate_ready = n >= TARGET_SAMPLE and bullish_n >= 8
    return {
        "schema": "sharpedge.vwap_bull_ab_aggregate.v1",
        "sessions_captured": len(sessions),
        "sessions_complete": n,
        "target_sample": TARGET_SAMPLE,
        "sample_progress": f"{n}/{TARGET_SAMPLE}",
        "bullish_sessions": bullish_n,
        "by_regime": by_regime,
        "contradictory_sessions": sum(1 for s in complete if s.get("contradictory_signals")),
        "evaluation_gate": "READY" if gate_ready else f"INSUFFICIENT (sessions={n}/30, bullish={bullish_n}/8) — do not conclude; extend observation",
        "promotion_policy": "research only; NO automatic promotion to production under any result",
        "rule_a_structural_gate": {side: side_stats("rule_a_structural_gate", side) for side in ("bull", "bear")},
        "rule_b_symmetric_vwap": {side: side_stats("rule_b_symmetric_vwap", side) for side in ("bull", "bear")},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("session", help="evaluate one captured tape")
    ev.add_argument("--tape", required=True)
    ev.add_argument("--levels", required=True, help="date-keyed card JSON with pdl/pdc/pdh/downside_intermediate")
    ev.add_argument("--out-dir", default=str(RESULTS_DIR))
    ag = sub.add_parser("aggregate", help="summarise all evaluated sessions")
    ag.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    if args.cmd == "session":
        report = evaluate_session(Path(args.tape), Path(args.levels), Path(args.out_dir))
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(json.dumps(aggregate(Path(args.results_dir)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
