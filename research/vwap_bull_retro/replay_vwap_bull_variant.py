#!/usr/bin/env python3
"""ISOLATED retrospective: VWAP-based bull confirmation vs the structural gate.

Read-only research harness. It does NOT modify the canonical activation spine,
send notifications, touch the production webhook, write monitor state, or alter
any historical performance record. It imports the real, frozen spine module to
obtain RULE A (production) byte-for-byte, and defines RULE B (a research-only
VWAP bull-gate variant) alongside it.

Point-in-time discipline (no look-ahead): at each replay minute ``now`` every
symbol's rows are truncated to ``time <= now`` BEFORE features (incl. VWAP) are
computed. This mirrors live behaviour and prevents future bars from leaking into
the running VWAP. Method matches scripts/replay_trade_card_components.py.

Rule A (canonical bull gate):  two SPY 5m closes above max(premarket_high, PDL)
Rule B (research variant):     two SPY 5m closes above SPY session VWAP
Everything else (cross-market QQQ/SMH VWAP confirmation, NVDA stability, the
entire bear branch, pdc/pdh target logic) is held identical between A and B so
the ONLY changed variable is the bull confirmation reference.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
# Frozen canonical spine we expect to import (integrity guard).
EXPECTED_CANONICAL_SHA256 = "352b87631905a8b9eb6a80669ea3638b1ce89c58e5857d6e2db85ee63479be7d"

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import monitor_trade_card_activation as canonical  # noqa: E402  (real frozen spine, rule A)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp(value: Any) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(str(value))
    return parsed.replace(tzinfo=ET) if parsed.tzinfo is None else parsed.astimezone(ET)


def load_sources(tape_path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(tape_path.read_text(encoding="utf-8"))
    sources: dict[str, dict[str, Any]] = {}
    for symbol, packet in payload["symbols"].items():
        rows = [
            {
                "time": timestamp(row["time"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume") or 0),
            }
            for row in packet["rows"]
        ]
        sources[symbol] = {
            "symbol": packet.get("symbol", symbol),
            "previous_close": float(packet.get("previous_close") or 0),
            "rows": rows,
        }
    return sources


def packet_at(source: dict[str, Any], now: dt.datetime) -> dict[str, Any]:
    """Truncate to <= now (no look-ahead), then reuse the spine's own packet."""
    rows = [r for r in source["rows"] if r["time"].date() == now.date() and r["time"] <= now]
    return canonical.session_packet(
        {"symbol": source["symbol"], "previous_close": source["previous_close"], "rows": rows}, now
    )


def evaluate_vwap_bull(packets, now, *, pdl, pdc, pdh, downside_intermediate):
    """RULE B: identical to canonical.evaluate EXCEPT the bull gate is SPY VWAP.

    Mirrors the frozen spine line-for-line; the only substituted variable is the
    bull confirmation reference (``bull_gate = spy['vwap']`` instead of the
    structural ``max(premarket_high, pdl)``). The bear branch and all target
    logic are copied unchanged so the comparison isolates one variable.
    """
    spy = packets["SPY"]
    pm_high = spy["premarket_high"]
    pm_low = spy["premarket_low"]
    structural_gate = max(v for v in (pm_high, pdl) if v is not None)
    base = {
        "checked_at": now.isoformat(),
        "spot": spy["last"],
        "premarket_high": pm_high,
        "premarket_low": pm_low,
        "vwap": spy["vwap"],
        "bull_gate": structural_gate,  # reported for parity; bull test uses VWAP below
        "gap_target": pdc,
        "upper_target": pdh,
        "downside_intermediate": downside_intermediate,
    }
    if now.time() < dt.time(9, 40):
        return {**base, "state": "waiting", "reason": "waiting for two completed post-open five-minute bars"}
    bars = spy["regular_5m"]
    if len(bars) < 2 or spy["vwap"] is None:
        return {**base, "state": "waiting", "reason": "post-open bars or VWAP unavailable"}

    cross_bull = canonical.above_vwap(packets["QQQ"]) and canonical.above_vwap(packets["SMH"])
    nvda_bars = packets["NVDA"]["regular_5m"]
    nvda_stable = len(nvda_bars) >= 4 and nvda_bars[-1]["low"] > min(b["low"] for b in nvda_bars[-4:-1])

    # --- the ONLY changed variable: bull confirmation references SPY VWAP ---
    bull_gate = spy["vwap"]
    spy_accepts_gate = all(bar["close"] > bull_gate for bar in bars[-2:])
    if spy_accepts_gate and cross_bull and nvda_stable:
        if bull_gate >= pdc or (spy["last"] or 0) >= pdc:
            return {
                **base,
                "state": "bull_completed_no_chase",
                "reason": "bull confirmation arrived after the gap objective was already reached",
                "evidence": ["two SPY closes above VWAP", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
            }
        return {
            **base,
            "state": "bull_activated",
            "reason": "repair branch confirmed (VWAP bull variant)",
            "invalidation": bull_gate,
            "targets": [pdc, pdh],
            "evidence": ["two SPY closes above VWAP", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
        }

    # Bear branch: copied unchanged from the frozen spine.
    recent = bars[-6:]
    failed_vwap_reclaim = any(bar["high"] >= spy["vwap"] for bar in recent[:-2]) and canonical.below_vwap(spy)
    cross_bear = canonical.below_vwap(packets["QQQ"]) and canonical.below_vwap(packets["SMH"])
    if failed_vwap_reclaim and cross_bear:
        targets = [downside_intermediate]
        if pm_low is not None:
            targets.append(pm_low)
        evidence = ["two SPY closes below VWAP", "failed VWAP reclaim", "QQQ/SMH below VWAP"]
        if (spy["last"] or 0) <= downside_intermediate:
            return {**base, "state": "bear_completed_no_chase",
                    "reason": "bear confirmation observed after the first downside objective was already reached",
                    "invalidation": spy["vwap"], "targets": targets, "evidence": evidence}
        return {**base, "state": "bear_activated",
                "reason": "continuation branch confirmed after failed VWAP reclaim",
                "invalidation": spy["vwap"], "targets": targets, "evidence": evidence}

    return {**base, "state": "waiting", "reason": "neither branch has full price and cross-market confirmation"}


def minute_range(session: dt.date) -> list[dt.datetime]:
    start = dt.datetime.combine(session, dt.time(9, 40, 47), ET)
    end = dt.datetime.combine(session, dt.time(16, 5, 47), ET)
    count = int((end - start).total_seconds() // 60)
    return [start + dt.timedelta(minutes=i) for i in range(count + 1)]


def run_rule(evaluator, sources, session, *, pdl, pdc, pdh, downside_intermediate):
    """Replay one evaluator minute-by-minute; capture first-of-each-kind events."""
    first = {}           # state -> {time, spot, latency_s, invalidation}
    activation = {}      # 'bull'/'bear' -> stored activation card
    invalidation_hit = {}  # 'bull'/'bear' -> {time, spot, level}
    target_before_conf = {}  # 'bull'/'bear' -> bool (completed_no_chase seen)
    spot_hi = spot_lo = None
    reached_pdc = reached_pdh = False
    reached_down = False
    open_dt = dt.datetime.combine(session, dt.time(9, 30), ET)

    for now in minute_range(session):
        packets = {sym: packet_at(src, now) for sym, src in sources.items()}
        if not packets["SPY"]["regular_5m"]:
            continue
        spot = packets["SPY"].get("last")
        if spot is not None:
            spot_hi = spot if spot_hi is None else max(spot_hi, spot)
            spot_lo = spot if spot_lo is None else min(spot_lo, spot)
            if spot >= pdc:
                reached_pdc = True
            if spot >= pdh:
                reached_pdh = True
            if spot <= downside_intermediate:
                reached_down = True
        card = evaluator(packets, now, pdl=pdl, pdc=pdc, pdh=pdh, downside_intermediate=downside_intermediate)
        st = card.get("state")
        if st and st not in first and st != "waiting":
            first[st] = {
                "time": now.isoformat(),
                "spot": spot,
                "latency_s_from_open": int((now - open_dt).total_seconds()),
                "invalidation": card.get("invalidation"),
            }
        for side in ("bull", "bear"):
            if st == f"{side}_activated" and side not in activation:
                activation[side] = card
            if st == f"{side}_completed_no_chase":
                target_before_conf[side] = True
        # false-activation probe: after an activation, did price breach its stored invalidation?
        for side, act in activation.items():
            lvl = act.get("invalidation")
            if side in invalidation_hit or lvl is None or spot is None:
                continue
            breached = (spot < lvl) if side == "bull" else (spot > lvl)
            if breached and now.isoformat() > act["checked_at"]:
                invalidation_hit[side] = {"time": now.isoformat(), "spot": spot, "level": lvl}

    bull_activated = "bull" in activation
    bear_activated = "bear" in activation
    return {
        "first_events": first,
        "bull_activated": bull_activated,
        "bear_activated": bear_activated,
        "bull_activation_latency_s": first.get("bull_activated", {}).get("latency_s_from_open"),
        "bear_activation_latency_s": first.get("bear_activated", {}).get("latency_s_from_open"),
        "target_before_confirmation": {
            "bull": bool(target_before_conf.get("bull")),
            "bear": bool(target_before_conf.get("bear")),
        },
        "false_activation_invalidation_breached": invalidation_hit,
        "missed_opportunity": {
            # target reached intraday but that side never activated at all
            "bull_gap_pdc_reached_no_activation": bool(reached_pdc and not bull_activated and not target_before_conf.get("bull")),
            "bull_upper_pdh_reached_no_activation": bool(reached_pdh and not bull_activated),
            "bear_downside_reached_no_activation": bool(reached_down and not bear_activated and not target_before_conf.get("bear")),
        },
        "session_spot_range": {"low": spot_lo, "high": spot_hi, "pdc": pdc, "pdh": pdh, "down": downside_intermediate},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--market-tape", required=True)
    ap.add_argument("--pdl", type=float, required=True)
    ap.add_argument("--pdc", type=float, required=True)
    ap.add_argument("--pdh", type=float, required=True)
    ap.add_argument("--downside-intermediate", type=float, required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    spine_hash = file_hash(Path(canonical.__file__))
    session = dt.date.fromisoformat(args.date)
    sources = load_sources(Path(args.market_tape))
    kw = dict(pdl=args.pdl, pdc=args.pdc, pdh=args.pdh, downside_intermediate=args.downside_intermediate)

    rule_a = run_rule(canonical.evaluate, sources, session, **kw)       # production
    rule_b = run_rule(evaluate_vwap_bull, sources, session, **kw)       # VWAP bull variant

    report = {
        "schema": "sharpedge.vwap_bull_retro.v1",
        "session": args.date,
        "integrity": {
            "canonical_spine_sha256": spine_hash,
            "expected_spine_sha256": EXPECTED_CANONICAL_SHA256,
            "spine_untouched": spine_hash == EXPECTED_CANONICAL_SHA256,
            "notifications_sent": 0,
            "broker_actions": 0,
            "production_state_writes": 0,
        },
        "method": {
            "look_ahead": "prevented (rows truncated to time<=now before VWAP)",
            "only_changed_variable": "bull confirmation reference (structural gate -> SPY VWAP)",
            "held_identical": ["bear branch", "QQQ/SMH VWAP cross", "NVDA stability", "pdc/pdh targets"],
        },
        "market_tape_sha256": file_hash(Path(args.market_tape)),
        "levels": kw,
        "rule_a_structural_gate": rule_a,
        "rule_b_vwap_bull": rule_b,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
