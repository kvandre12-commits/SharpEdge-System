#!/usr/bin/env python3
"""Independent WATCH observer process.

Reads the cockpit signal read-only and emits WATCH observations with their own
lifecycle: freshness check, per-session deduplication, research ledger, and a
WATCH-specific webhook. It runs no activation card and carries no strategy
levels. It neither gates nor is gated by the activation spine.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accounting import ledger as accounting_ledger
from watch_observer import ledger, notify
from watch_observer.observer import observe

ET = ZoneInfo("America/New_York")
DEFAULT_SIGNAL = ROOT / "outputs" / "signal.json"
DEFAULT_LEDGER = ROOT / "outputs" / "watch_observer" / "ledger.jsonl"
DEFAULT_STATE = ROOT / "outputs" / "watch_observer" / "state.json"
DEFAULT_LATEST = ROOT / "outputs" / "watch_observer" / "latest.json"


def load_signal(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def tick(args: argparse.Namespace, now: dt.datetime) -> dict:
    signal = load_signal(Path(args.signal))
    observation = observe(
        signal,
        now,
        max_age_minutes=args.max_age_minutes,
        conviction_floor=args.conviction_floor,
    )
    Path(args.latest).parent.mkdir(parents=True, exist_ok=True)
    ledger._atomic_write(Path(args.latest), json.dumps(observation, indent=2, sort_keys=True) + "\n")
    if observation.get("state") not in ("watch_emerging_bull", "watch_emerging_bear"):
        return {"fired": False, "observation": observation}

    sig = observation["signature"]
    state = ledger.load_state(Path(args.state))
    if ledger.already_notified(state, sig):
        return {"fired": False, "deduped": True, "observation": observation}

    webhook = notify.resolve_watch_webhook()
    if args.dry_run:
        delivery = {"channel": "dry_run", "ok": True}
    else:
        delivery = notify.deliver(
            observation,
            use_discord=args.discord,
            notification_id=args.notification_id,
            webhook=webhook,
        )
    ledger.append_ledger(
        Path(args.ledger),
        {**observation, "delivery": delivery, "ledger_recorded_at": now.astimezone(ET).isoformat()},
    )
    ledger.save_state(Path(args.state), ledger.record_notified(state, sig, observation, delivery))
    # Mirror into the isolated accounting ledger (watch_observations class).
    accounting_ledger.append_entry(
        Path(args.accounting_root),
        "watch_observations",
        event_id=sig,
        session_date=observation["session_date"],
        source_ref=str(args.ledger),
        summary=f"{observation['state']} {observation.get('setup_tag')} conv {observation.get('setup_conviction_score')}",
        payload={"authority": "none", "direction": observation.get("direction"), "delivery": delivery.get("channel")},
        now=now,
    )
    return {"fired": True, "delivery": delivery, "observation": observation}


def run(args: argparse.Namespace) -> None:
    session = dt.date.fromisoformat(args.date)
    while True:
        now = dt.datetime.now(ET)
        if now.date() != session or now.time() > dt.time(16, 5):
            print(f"[watch] outside session {session}; stopping at {now.isoformat()}")
            break
        result = tick(args, now)
        obs = result["observation"]
        if result["fired"]:
            print(f"[watch] FIRED {obs['state']} {obs.get('setup_tag')} conv {obs.get('setup_conviction_score')} -> {result['delivery']['channel']}")
        elif result.get("deduped"):
            print(f"[watch] already notified {obs.get('signature')}")
        else:
            print(f"[watch] {obs.get('state')}: {obs.get('reason')}")
        if args.once:
            break
        time.sleep(args.interval)


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--signal", default=str(DEFAULT_SIGNAL))
    out.add_argument("--date", default=dt.datetime.now(ET).date().isoformat())
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--max-age-minutes", type=int, default=15)
    out.add_argument("--conviction-floor", type=int, default=60)
    out.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    out.add_argument("--state", default=str(DEFAULT_STATE))
    out.add_argument("--latest", default=str(DEFAULT_LATEST))
    out.add_argument("--accounting-root", default=str(ROOT / "outputs"))
    out.add_argument("--notification-id", type=int, default=16122026)
    out.add_argument("--discord", action="store_true")
    out.add_argument("--dry-run", action="store_true")
    out.add_argument("--once", action="store_true")
    return out


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
