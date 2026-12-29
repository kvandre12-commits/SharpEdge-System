#!/usr/bin/env python3
"""Independent exhaustion WATCH advisory bot.

Consumes SharpEdge research signal/permission receipts and emits WATCH-only
operator advisories. It never reads or writes canonical trade-card state and
has no authority to activate, gate, invalidate, complete, or reinterpret a
trade card. This is the extracted advisory behavior from the 2026-12-14 mixed
implementation; no new trading logic is introduced here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from send_trade_card_to_discord import send as send_discord

ET = ZoneInfo("America/New_York")
SCHEMA = "sharpedge.exhaustion_advisory.v1"
COMPONENT = "exhaustion_watch_advisory"
MAX_AGE_MINUTES = 15


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def append_log(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def _field(value: Any, *path: str) -> Any:
    current = value
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def normalize(source: dict[str, Any]) -> dict[str, Any]:
    """Normalize live signal.json or archived permission receipt shape."""
    permission = source.get("trade_permission")
    if isinstance(permission, dict):
        conviction = permission.get("setup_conviction")
        gate = permission.get("trade_gate")
        bias = permission.get("bias")
    else:
        conviction = source.get("setup_conviction")
        gate = source.get("gate")
        bias = source.get("bias")
    return {
        "ts": source.get("ts"),
        "spot": source.get("spot"),
        "vwap": source.get("vwap"),
        "vs_vwap": source.get("vs_vwap"),
        "conviction": conviction if isinstance(conviction, dict) else {},
        "research_gate": gate,
        "research_bias": bias,
    }


def advisory_decision(
    source: dict[str, Any], observed_at: dt.datetime, *, enforce_freshness: bool = True
) -> dict[str, Any] | None:
    """Extract the bounded WATCH rule from the mixed implementation."""
    view = normalize(source)
    try:
        stamp = dt.datetime.fromisoformat(str(view["ts"] or ""))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=ET)
    stamp = stamp.astimezone(ET)
    age = (observed_at.astimezone(ET) - stamp).total_seconds() / 60.0
    if enforce_freshness and (age < 0 or age > MAX_AGE_MINUTES):
        return None
    conviction = view["conviction"]
    tag = conviction.get("setup_tag")
    score = conviction.get("setup_conviction_score")
    setup_gate = conviction.get("setup_gate")
    setup_bias = conviction.get("bias")
    fresh = _field(conviction, "fresh_setup_evidence", "status")
    if (
        not isinstance(tag, str)
        or not tag.strip()
        or isinstance(score, bool)
        or not isinstance(score, (int, float))
        or score < 60
        or setup_gate != "EMERGING"
        or setup_bias not in ("CALLS", "PUTS")
        or str(fresh or "") not in ("fresh_actionable_setup", "ACTIONABLE")
        or view["research_gate"] != "BLOCK"
        or view["research_bias"] != "NEUTRAL"
    ):
        return None
    direction = "up" if setup_bias == "CALLS" else "down"
    signature = f"{direction}:{tag}:{float(score):.8f}"
    return {
        "schema": SCHEMA,
        "component": COMPONENT,
        "event": "exhaustion_watch",
        "signature": signature,
        "source_ts": stamp.isoformat(),
        "observed_at": observed_at.isoformat(),
        "setup_tag": tag,
        "setup_score": float(score),
        "setup_bias": setup_bias,
        "watch_direction": direction,
        "detail": conviction.get("reason"),
        "spot": view["spot"],
        "vwap": view["vwap"],
        "vs_vwap": view["vs_vwap"],
        "authority": "advisory_only",
        "canonical_trade_card_read": False,
        "canonical_trade_card_modified": False,
        "trade_card_effect": "none",
        "instruction": "WATCH only; not a GO; canonical trade card remains authoritative",
    }


def notification_text(event: dict[str, Any]) -> str:
    return (
        f"**SharpEdge EXHAUSTION WATCH (not a GO): {event['setup_tag']}**\n"
        f"Research conviction {event['setup_score']:.0f} | watch reversal {event['watch_direction']}.\n"
        f"{event.get('detail') or 'Fresh actionable exhaustion evidence.'}\n"
        "Independent advisory only — canonical trade-card authority is unchanged."
    )


def deliver(event: dict[str, Any], *, discord: bool, notification_id: int) -> dict[str, Any]:
    message = notification_text(event)
    if discord:
        try:
            receipt = send_discord(message)
            return {"channel": "discord", "receipt": receipt if isinstance(receipt, dict) else {}}
        except Exception:
            pass
    subprocess.run(
        ["termux-notification", "--id", str(notification_id), "--title", "SharpEdge exhaustion WATCH — not a GO",
         "--content", message.replace("**", ""), "--priority", "high", "--sound"],
        check=True,
    )
    return {"channel": "termux", "receipt": {}}


def run_once(args: argparse.Namespace, now: dt.datetime | None = None) -> list[dict[str, Any]]:
    observed_at = now or dt.datetime.now(ET)
    source = load_json(Path(args.signal))
    state = load_json(Path(args.state))
    notified = set(state.get("notified_signatures") or [])
    event = advisory_decision(source, observed_at)
    emitted = []
    if event is not None and event["signature"] not in notified:
        delivery = deliver(event, discord=args.discord, notification_id=args.notification_id)
        notified.add(event["signature"])
        emitted.append({**event, "delivery": delivery})
        append_log(Path(args.log), emitted[-1])
    write_json(
        Path(args.state),
        {
            "schema": "sharpedge.exhaustion_advisory_state.v1",
            "component": COMPONENT,
            "notified_signatures": sorted(notified),
            "last_checked_at": observed_at.isoformat(),
            "last_events": emitted,
        },
    )
    return emitted


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--date", required=True)
    out.add_argument("--signal", required=True)
    out.add_argument("--state", required=True)
    out.add_argument("--log", required=True)
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--notification-id", type=int, default=12142062)
    out.add_argument("--discord", action="store_true")
    out.add_argument("--once", action="store_true")
    return out


def main() -> None:
    args = parser().parse_args()
    session = dt.date.fromisoformat(args.date)
    while True:
        now = dt.datetime.now(ET)
        if now.date() != session or now.time() > dt.time(16, 5):
            break
        run_once(args, now)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
