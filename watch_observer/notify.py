"""Independent WATCH webhook + notification.

Uses a WATCH-specific webhook only. It never reads the activation spine's own
webhook configuration, so the two notification channels stay fully decoupled.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WATCH_WEBHOOK_ENV = "WATCH_DISCORD_WEBHOOK_URL"
WATCH_WEBHOOK_FILE = ROOT / ".operator" / "watch_webhook_url"


def resolve_watch_webhook(
    env: dict[str, str] | None = None,
    webhook_file: Path | None = None,
) -> str:
    environment = os.environ if env is None else env
    url = (environment.get(WATCH_WEBHOOK_ENV) or "").strip()
    if url:
        return url
    path = webhook_file or WATCH_WEBHOOK_FILE
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def render(observation: dict[str, Any]) -> tuple[str, str]:
    tag = observation.get("setup_tag") or "emerging setup"
    score = observation.get("setup_conviction_score")
    score_text = f"{score:.0f}" if isinstance(score, (int, float)) and not isinstance(score, bool) else "--"
    spot = observation.get("signal_spot")
    spot_text = f"{spot:.2f}" if isinstance(spot, (int, float)) and not isinstance(spot, bool) else "--"
    detail = observation.get("setup_detail") or ""
    context = observation.get("monolith_context") or {}
    title = f"SharpEdge WATCH (not a GO): {tag}"
    body = (
        f"SPY {spot_text} | conviction {score_text} | {observation.get('direction', '').upper()} | "
        f"{detail} | monolith gate {context.get('trade_gate')} (context only)"
    )
    return title, body


def discord_text(observation: dict[str, Any]) -> str:
    title, body = render(observation)
    return (
        f" **{title}**\n{body}\n\n"
        f"Observed: `{observation.get('observed_at')}` | signal `{observation.get('signal_ts')}`\n"
        "Independent WATCH observation. No broker action. "
        "Does not gate or activate any trade."
    )


def post_discord(
    webhook: str,
    content: str,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: int = 15,
) -> dict[str, Any]:
    payload = json.dumps({"content": content}).encode("utf-8")
    request = urllib.request.Request(
        webhook,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "SharpEdge-WATCH/1.0"},
        method="POST",
    )
    with opener(request, timeout=timeout) as response:
        body = response.read()
    return json.loads(body) if body else {}


def termux_notify(title: str, body: str, notification_id: int) -> None:
    subprocess.run(
        [
            "termux-notification",
            "--id",
            str(notification_id),
            "--title",
            title,
            "--content",
            body,
            "--priority",
            "high",
            "--sound",
            "--vibrate",
            "250,150,250",
        ],
        check=True,
    )


def deliver(
    observation: dict[str, Any],
    *,
    use_discord: bool,
    notification_id: int,
    webhook: str = "",
) -> dict[str, Any]:
    title, body = render(observation)
    if use_discord and webhook:
        try:
            receipt = post_discord(webhook, discord_text(observation))
            return {"channel": "discord", "ok": True, "receipt_id": receipt.get("id")}
        except Exception as exc:  # noqa: BLE001 - fall back to local notification
            termux_notify(f"WATCH fallback — {title}", body, notification_id)
            return {"channel": "termux_fallback", "ok": True, "error": str(exc)}
    termux_notify(title, body, notification_id)
    return {"channel": "termux", "ok": True}
