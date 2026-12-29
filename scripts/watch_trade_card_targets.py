#!/usr/bin/env python3
"""Independent target-hit/no-chase receipt watcher.

This process consumes canonical trade-card activation receipts and SPY prices.
It has no decision authority: it cannot activate, gate, invalidate, complete, or
rewrite a trade card. A target hit is an operator receipt only and never thesis
invalidation. State, logs, and notifications are owned by this component.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from outcome_first_targets import primary_target
from send_trade_card_to_discord import send as send_discord

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/SPY"
SCHEMA = "sharpedge.trade_card_target_receipt.v1"
COMPONENT = "trade_card_target_watcher"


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


def fetch_spy(timeout: int = 15) -> tuple[float | None, list[dict[str, Any]]]:
    url = YAHOO_URL + "?interval=1m&range=1d&includePrePost=true"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    rows = []
    for stamp, high, low, close in zip(
        result["timestamp"], quote["high"], quote["low"], quote["close"]
    ):
        if close is None:
            continue
        rows.append(
            {
                "time": dt.datetime.fromtimestamp(stamp, dt.UTC).astimezone(ET),
                "high": float(high if high is not None else close),
                "low": float(low if low is not None else close),
                "close": float(close),
            }
        )
    return (rows[-1]["close"] if rows else None), rows


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _activation_time(activation: dict[str, Any]) -> dt.datetime | None:
    try:
        value = dt.datetime.fromisoformat(str(activation.get("checked_at") or ""))
    except ValueError:
        return None
    return value.replace(tzinfo=ET) if value.tzinfo is None else value.astimezone(ET)


def _stored_activation(canonical: dict[str, Any], direction: str) -> dict[str, Any] | None:
    """Return only an activation proven delivered by the canonical component."""
    notified = set(canonical.get("notified_states") or [])
    if f"{direction}_activated" not in notified:
        return None
    activations = canonical.get("activations")
    if isinstance(activations, dict) and isinstance(activations.get(direction), dict):
        return activations[direction]
    last = canonical.get("last_notification")
    if isinstance(last, dict) and last.get("state") == f"{direction}_activated":
        return last
    return None


def receipt_id(direction: str, activation: dict[str, Any], target: float) -> str:
    return f"{direction}:{activation.get('checked_at')}:{target:.8f}"


def legacy_delivered(canonical: dict[str, Any], direction: str) -> bool:
    """A mixed/original monitor already sent this receipt; never duplicate it."""
    notified = set(canonical.get("notified_states") or [])
    return f"{direction}_completed_no_chase" in notified


def target_event(
    canonical: dict[str, Any],
    direction: str,
    *,
    spot: float | None,
    rows: list[dict[str, Any]],
    observed_at: dt.datetime,
) -> dict[str, Any] | None:
    """Observe a stored first-target cross without changing card authority."""
    activation = _stored_activation(canonical, direction)
    if activation is None or legacy_delivered(canonical, direction):
        return None
    targets = activation.get("targets")
    if not isinstance(targets, list) or not targets:
        return None
    # Outcome-first (2026-12-22): the receipt fires on the graded 1R primary
    # recomputed from the stored (spot, invalidation) — never on a stretch
    # structural level, and never on targets[0] of a legacy card where that
    # slot held a far prior-day level. No usable invalidation -> silent.
    target = primary_target(direction, activation.get("spot"), activation.get("invalidation"))
    if target is None:
        return None
    activated_at = _activation_time(activation)
    if target is None or activated_at is None:
        return None
    after = [row for row in rows if isinstance(row.get("time"), dt.datetime) and row["time"] > activated_at]
    values = [
        _number(row.get("high" if direction == "bull" else "low"))
        for row in after
    ]
    values = [value for value in values if value is not None]
    extreme = (max(values) if direction == "bull" else min(values)) if values else None
    live_cross = spot is not None and (spot >= target if direction == "bull" else spot <= target)
    history_cross = extreme is not None and (extreme >= target if direction == "bull" else extreme <= target)
    if not (live_cross or history_cross):
        return None
    return {
        "schema": SCHEMA,
        "component": COMPONENT,
        "event": "target_hit_no_chase",
        "receipt_id": receipt_id(direction, activation, target),
        "direction": direction,
        "observed_at": observed_at.isoformat(),
        "activation_checked_at": activation.get("checked_at"),
        "target": target,
        "spot": spot,
        "post_activation_extreme": extreme,
        "stored_invalidation": _number(activation.get("invalidation")),
        "authority": "receipt_only",
        "canonical_state_modified": False,
        "thesis_effect": "none",
        "target_achievement_is_invalidation": False,
        "instruction": "target hit; no chase; consult canonical card for thesis state",
    }


def events_from_receipts(
    canonical: dict[str, Any], *, spot: float | None, rows: list[dict[str, Any]], observed_at: dt.datetime
) -> list[dict[str, Any]]:
    return [
        event
        for direction in ("bull", "bear")
        if (event := target_event(canonical, direction, spot=spot, rows=rows, observed_at=observed_at))
    ]


def notification_text(event: dict[str, Any]) -> str:
    side = str(event["direction"]).upper()
    spot = event.get("spot")
    spot_text = f"{spot:.2f}" if isinstance(spot, (int, float)) else "--"
    return (
        f"**SharpEdge {side} TARGET HIT — no chase**\n"
        f"SPY {spot_text} | stored target {event['target']:.2f} traded.\n"
        "Target achievement does **not** invalidate or end the canonical thesis.\n"
        "Receipt-only sidecar — canonical trade-card authority is unchanged."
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
        ["termux-notification", "--id", str(notification_id), "--title", "SharpEdge target hit — no chase",
         "--content", message.replace("**", ""), "--priority", "high", "--sound"],
        check=True,
    )
    return {"channel": "termux", "receipt": {}}


def run_once(args: argparse.Namespace, now: dt.datetime | None = None) -> list[dict[str, Any]]:
    observed_at = now or dt.datetime.now(ET)
    canonical = load_json(Path(args.canonical_state))
    sidecar_state = load_json(Path(args.state))
    notified = set(sidecar_state.get("notified_receipts") or [])
    spot, rows = fetch_spy()
    candidates = events_from_receipts(canonical, spot=spot, rows=rows, observed_at=observed_at)
    emitted = []
    for event in candidates:
        if event["receipt_id"] in notified:
            continue
        delivery = deliver(event, discord=args.discord, notification_id=args.notification_id)
        notified.add(event["receipt_id"])
        emitted.append({**event, "delivery": delivery})
        append_log(Path(args.log), emitted[-1])
    write_json(
        Path(args.state),
        {
            "schema": "sharpedge.trade_card_target_watcher_state.v1",
            "component": COMPONENT,
            "notified_receipts": sorted(notified),
            "last_checked_at": observed_at.isoformat(),
            "last_events": emitted,
        },
    )
    return emitted


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--date", required=True)
    out.add_argument("--canonical-state", required=True)
    out.add_argument("--state", required=True)
    out.add_argument("--log", required=True)
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--notification-id", type=int, default=12142061)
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
        try:
            run_once(args, now)
        except Exception as exc:
            append_log(Path(args.log), {
                "schema": SCHEMA,
                "component": COMPONENT,
                "event": "poll_failed",
                "observed_at": now.isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
                "authority": "receipt_only",
            })
            if args.once:
                raise
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
