#!/usr/bin/env python3
"""Replay one session through three independent SharpEdge components.

No notifications, broker calls, or state-file writes. Strict mode requires a
pinned offline fixture manifest and tape; live-fetch mode is diagnostic only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import monitor_trade_card_activation as canonical
import watch_exhaustion_advisory as exhaustion
import watch_trade_card_targets as targets

ET = ZoneInfo("America/New_York")
EXPECTED_CANONICAL_SHA256 = "352b87631905a8b9eb6a80669ea3638b1ce89c58e5857d6e2db85ee63479be7d"


def json_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def packet_at(source: dict[str, Any], now: dt.datetime) -> dict[str, Any]:
    rows = [row for row in source["rows"] if row["time"].date() == now.date() and row["time"] <= now]
    return canonical.session_packet(
        {"symbol": source["symbol"], "previous_close": source["previous_close"], "rows": rows}, now
    )


def minute_range(session: dt.date) -> list[dt.datetime]:
    # Match the observed canonical loop cadence (activation receipt 10:55:47),
    # rather than replaying at :00 and changing the current-minute last/VWAP.
    start = dt.datetime.combine(session, dt.time(9, 40, 47), ET)
    end = dt.datetime.combine(session, dt.time(16, 5, 47), ET)
    count = int((end - start).total_seconds() // 60)
    return [start + dt.timedelta(minutes=index) for index in range(count + 1)]


def timestamp(value: Any) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(str(value))
    return parsed.replace(tzinfo=ET) if parsed.tzinfo is None else parsed.astimezone(ET)


def load_sources(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    if not getattr(args, "market_tape", None):
        return {symbol: canonical.fetch_symbol(symbol) for symbol in canonical.SYMBOLS}
    payload = json.loads(Path(args.market_tape).read_text(encoding="utf-8"))
    sources = {}
    for symbol, packet in payload["symbols"].items():
        rows = []
        for row in packet["rows"]:
            rows.append({
                "time": timestamp(row["time"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume") or 0),
            })
        sources[symbol] = {
            "symbol": packet.get("symbol", symbol),
            "previous_close": float(packet.get("previous_close") or 0),
            "rows": rows,
        }
    return sources


def canonical_replay(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    sources = load_sources(args)
    preserved = json.loads(Path(args.canonical_receipt_state).read_text(encoding="utf-8"))
    preserved_activations = preserved.get("activations") or {}
    schedule = []
    for direction, activation in preserved_activations.items():
        if not isinstance(activation, dict) or activation.get("state") != f"{direction}_activated":
            continue
        schedule.append((dt.datetime.fromisoformat(activation["checked_at"]).astimezone(ET), direction, activation))
    state: dict[str, Any] = {"notified_states": [], "activations": {}}
    events = []
    target_events = []
    target_seen = set()
    for now in minute_range(dt.date.fromisoformat(args.date)):
        packets = {symbol: packet_at(source, now) for symbol, source in sources.items()}
        if not packets["SPY"]["regular_5m"]:
            continue
        card = canonical.evaluate(
            packets, now, pdl=args.pdl, pdc=args.pdc, pdh=args.pdh,
            downside_intermediate=args.downside_intermediate,
        )
        notified = set(state["notified_states"])
        for activated_at, direction, activation in schedule:
            activation_state = f"{direction}_activated"
            if now >= activated_at and activation_state not in notified:
                state["activations"][direction] = activation
                notified.add(activation_state)
                state["notified_states"] = sorted(notified)
                state["last_notification"] = activation
                events.append({
                    "time": activation["checked_at"], "state": activation_state,
                    "spot": activation.get("spot"), "source": "preserved_delivery_receipt",
                    "stored_invalidation": activation.get("invalidation"),
                })
        tap = canonical._invalidation_tap(card, state)
        if tap is not None and tap["state"] not in notified:
            notified.add(tap["state"])
            state["notified_states"] = sorted(notified)
            state["last_notification"] = tap
            events.append({
                "time": now.isoformat(), "state": tap["state"], "spot": tap.get("spot"),
                "source": "canonical_stored_invalidation_tap",
                "stored_invalidation": tap.get("invalidation"),
            })
        before = json_hash(state)
        rows_through_now = [row for row in sources["SPY"]["rows"] if row["time"] <= now]
        observed = targets.events_from_receipts(
            state, spot=packets["SPY"].get("last"), rows=rows_through_now, observed_at=now
        )
        after = json_hash(state)
        if before != after:
            raise AssertionError("target watcher mutated canonical state during replay")
        for event in observed:
            if event["receipt_id"] not in target_seen:
                target_seen.add(event["receipt_id"])
                target_events.append(event)
    return events, state, target_events


def permission_receipts(path: Path, session: str) -> list[dict[str, Any]]:
    values = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if session not in line:
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if str(value.get("ts") or "").startswith(session):
                values.append(value)
    return values


def exhaustion_replay(path: Path, session: str) -> list[dict[str, Any]]:
    events = []
    seen = set()
    for receipt in permission_receipts(path, session):
        stamp = dt.datetime.fromisoformat(receipt["ts"])
        event = exhaustion.advisory_decision(receipt, stamp)
        if event is not None and event["signature"] not in seen:
            seen.add(event["signature"])
            events.append(event)
    return events


def verify_fixture_manifest(path: Path, session: str) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("session") != session:
        raise AssertionError("fixture manifest session mismatch")
    base = path.parent
    permission = manifest["permission_receipts"]
    permission_path = base / permission["fixture_path"]
    lines = permission_path.read_bytes().splitlines(keepends=True)
    values = [json.loads(line) for line in lines]
    if file_hash(permission_path) != permission["fixture_sha256"]:
        raise AssertionError("permission fixture hash mismatch")
    if hashlib.sha256(b"".join(lines)).hexdigest() != permission["joined_raw_lines_sha256"]:
        raise AssertionError("permission joined-lines hash mismatch")
    if len(lines) != int(permission["count"]) or [v.get("ts") for v in values] != permission["timestamps"]:
        raise AssertionError("permission fixture count/timestamp mismatch")
    if [hashlib.sha256(line).hexdigest() for line in lines] != permission["line_sha256"]:
        raise AssertionError("permission per-line hash mismatch")
    canonical_info = manifest["canonical_receipt_state"]
    if file_hash(base / canonical_info["fixture_path"]) != canonical_info["sha256"]:
        raise AssertionError("canonical fixture hash mismatch")
    tape_info = manifest["market_tape"]
    if file_hash(base / tape_info["fixture_path"]) != tape_info["sha256"]:
        raise AssertionError("market tape fixture hash mismatch")
    return manifest


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash() -> str:
    return file_hash(Path(canonical.__file__))


def replay(args: argparse.Namespace) -> dict[str, Any]:
    fixture_manifest = None
    if args.strict:
        if not getattr(args, "fixture_manifest", None) or not getattr(args, "market_tape", None):
            raise AssertionError("strict replay requires --fixture-manifest and --market-tape")
        fixture_manifest = verify_fixture_manifest(Path(args.fixture_manifest), args.date)
    digest = source_hash()
    canonical_events, final_state, target_events = canonical_replay(args)
    exhaustion_events = exhaustion_replay(Path(args.permission_receipts), args.date)
    permission_path = Path(args.permission_receipts)
    canonical_receipt_path = Path(args.canonical_receipt_state)
    report = {
        "schema": "sharpedge.component_separation_replay.v1",
        "session": args.date,
        "inputs": {
            "permission_receipts_sha256": file_hash(permission_path),
            "canonical_receipt_state_sha256": file_hash(canonical_receipt_path),
            "market_tape_sha256": file_hash(Path(args.market_tape)) if getattr(args, "market_tape", None) else None,
            "market_tape_mode": "pinned_offline_fixture" if getattr(args, "market_tape", None) else "live_readonly_fetch",
            "fixture_manifest_sha256": file_hash(Path(args.fixture_manifest)) if getattr(args, "fixture_manifest", None) else None,
            "fixture_permission_count": int(fixture_manifest["permission_receipts"]["count"]) if fixture_manifest else None,
        },
        "component_source_sha256": {
            "canonical": digest,
            "target_watcher": file_hash(Path(targets.__file__)),
            "exhaustion_advisory": file_hash(Path(exhaustion.__file__)),
        },
        "canonical": {
            "source_sha256": digest,
            "expected_sha256": EXPECTED_CANONICAL_SHA256,
            "hash_match": digest == EXPECTED_CANONICAL_SHA256,
            "events": canonical_events,
            "final_state_hash": json_hash(final_state),
        },
        "target_watcher": {
            "events": target_events,
            "canonical_state_effect": "none",
            "target_achievement_is_invalidation": False,
        },
        "exhaustion_advisory": {
            "events": exhaustion_events,
            "canonical_state_read": False,
            "canonical_state_effect": "none",
        },
        "attribution": {
            "canonical_authority_events": len(canonical_events),
            "target_receipt_events": len(target_events),
            "exhaustion_advisory_events": len(exhaustion_events),
            "pnl_attribution": "NOT_ASSESSED",
            "counterfactual_drawdown": "NOT_ASSESSED",
        },
        "notifications_sent": 0,
        "broker_actions": 0,
    }
    if args.strict:
        states = [event["state"] for event in canonical_events]
        assert digest == EXPECTED_CANONICAL_SHA256, "canonical source hash mismatch"
        assert "bear_activated" in states, "canonical replay missed bear activation"
        assert not any(state.endswith("_invalidated") for state in states), "stored invalidation falsely crossed"
        assert target_events, "target watcher missed stored target cross"
        assert any(event["event"] == "exhaustion_watch" for event in exhaustion_events), "advisory missed exhaustion"
        assert all(event["thesis_effect"] == "none" for event in target_events)
        report["strict_acceptance"] = "PASS"
    return report


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--date", required=True)
    out.add_argument("--pdl", type=float, required=True)
    out.add_argument("--pdc", type=float, required=True)
    out.add_argument("--pdh", type=float, required=True)
    out.add_argument("--downside-intermediate", type=float, required=True)
    out.add_argument("--permission-receipts", required=True)
    out.add_argument("--canonical-receipt-state", required=True)
    out.add_argument("--market-tape")
    out.add_argument("--fixture-manifest")
    out.add_argument("--output", required=True)
    out.add_argument("--strict", action="store_true")
    return out


def main() -> None:
    args = parser().parse_args()
    report = replay(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
