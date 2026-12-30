#!/usr/bin/env python3
"""Independent bounce-adjudication WATCH advisory (shadow, advisory-only).

Fetches today's Yahoo 1m SPY bars itself (no canonical state), runs the pure
`bounce_adjudicator.adjudicate` over hard levels, and notifies once per
confirmed bounce signature. Never reads/writes canonical trade-card state,
imports no strategy/monolith module, and grants no trade authority — the
promoted-webhook separation contract, mirrored from watch_exhaustion_advisory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))
sys.path.insert(0, str(ROOT / "scripts"))

from bounce_adjudicator import adjudicate  # noqa: E402
from market_data_sources import (  # noqa: E402
    fetch_yahoo_intraday_session_rows,
    fetch_yahoo_prior_day_levels,
)
from send_trade_card_to_discord import send as send_discord  # noqa: E402
from setups import opening_range  # noqa: E402

ET = ZoneInfo("America/New_York")
SCHEMA = "sharpedge.bounce_advisory.v1"
COMPONENT = "bounce_watch_advisory"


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


def build_levels(bars: list[tuple]) -> dict[str, Any]:
    levels: dict[str, Any] = {}
    try:
        levels.update(fetch_yahoo_prior_day_levels("SPY")[0])
    except Exception:
        pass
    try:
        orh, orl = opening_range(bars)
        levels["ORH"], levels["ORL"] = orh, orl
    except Exception:
        pass
    return levels


def bounce_decision(bars: list[tuple], levels: dict[str, Any],
                    *, observed_at: dt.datetime) -> dict[str, Any] | None:
    """One fresh confirmed bounce -> advisory event, else None."""
    if not bars:
        return None
    packet = adjudicate(bars, levels)
    if not packet.get("active") or packet.get("state") != "bounce_confirmed":
        return None
    last_minute = int(bars[-1][0])
    if last_minute > 390:  # stale tape: last bar older than ~6.5h into session
        return None
    signature = (f"{packet['bias']}:{packet['level_name']}:"
                 f"{packet['level_price']:.2f}:{packet['stab_price']:.2f}")
    return {
        "schema": SCHEMA, "component": COMPONENT, "event": "bounce_watch",
        "signature": signature, "observed_at": observed_at.isoformat(),
        "setup_tag": f"{packet['side'].upper()} BOUNCE (failed acceptance)",
        "setup_score": float(packet["score"]), "setup_bias": packet["bias"],
        "watch_direction": "up" if packet["bias"] == "CALLS" else "down",
        "detail": packet.get("reason"),
        "level_name": packet.get("level_name"),
        "level_price": packet.get("level_price"),
        "stab_price": packet.get("stab_price"),
        "rsi_value": packet.get("rsi_value"),
        "rsi_pctb": packet.get("rsi_pctb"),
        "spot": float(bars[-1][4]),
        "authority": "advisory_only",
        "canonical_trade_card_read": False,
        "canonical_trade_card_modified": False,
        "trade_card_effect": "none",
        "instruction": "WATCH only; not a GO; canonical trade card remains authoritative",
    }


def notification_text(event: dict[str, Any]) -> str:
    return (
        f"**SharpEdge BOUNCE WATCH (not a GO): {event['setup_tag']}**\n"
        f"Adjudicator {event['setup_score']:.0f} | watch reversal {event['watch_direction']}.\n"
        f"{event.get('detail') or 'Failed acceptance at a hard level.'}\n"
        f"Level {event.get('level_name')} ${event.get('level_price')} | "
        f"stab ${event.get('stab_price')} | RSI {event.get('rsi_value')} %B {event.get('rsi_pctb')}.\n"
        "Shadow advisory only — canonical trade-card authority is unchanged."
    )


def deliver(event: dict[str, Any], *, discord: bool, notification_id: int) -> dict[str, Any]:
    message = notification_text(event)
    if discord:
        try:
            receipt = send_discord(message)
            return {"channel": "discord",
                    "receipt": receipt if isinstance(receipt, dict) else {}}
        except Exception:
            pass
    subprocess.run(
        ["termux-notification", "--id", str(notification_id),
         "--title", "SharpEdge bounce WATCH — not a GO",
         "--content", message.replace("**", ""), "--priority", "high", "--sound"],
        check=True,
    )
    return {"channel": "termux", "receipt": {}}


def run_once(args: argparse.Namespace, now: dt.datetime | None = None) -> list[dict[str, Any]]:
    observed_at = now or dt.datetime.now(ET)
    state = load_json(Path(args.state))
    notified = set(state.get("notified_signatures") or [])
    emitted: list[dict[str, Any]] = []
    event = None
    try:
        bars, _src = fetch_yahoo_intraday_session_rows("SPY", interval="1m", range_="1d", timeout=20)
        event = bounce_decision(bars, build_levels(bars), observed_at=observed_at)
    except Exception as exc:  # fail-soft: a fetch hiccup never crashes the loop
        event = None
        write_json(Path(args.state), {
            "schema": "sharpedge.bounce_advisory_state.v1", "component": COMPONENT,
            "notified_signatures": sorted(notified),
            "last_checked_at": observed_at.isoformat(), "last_events": [],
            "last_error": f"{type(exc).__name__}: {exc}",
        })
        return emitted
    if event is not None and event["signature"] not in notified:
        delivery = deliver(event, discord=args.discord,
                           notification_id=args.notification_id)
        notified.add(event["signature"])
        emitted.append({**event, "delivery": delivery})
        append_log(Path(args.log), emitted[-1])
    write_json(Path(args.state), {
        "schema": "sharpedge.bounce_advisory_state.v1", "component": COMPONENT,
        "notified_signatures": sorted(notified),
        "last_checked_at": observed_at.isoformat(), "last_events": emitted,
    })
    return emitted


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--date", required=True)
    out.add_argument("--state", required=True)
    out.add_argument("--log", required=True)
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--notification-id", type=int, default=12142063)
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
