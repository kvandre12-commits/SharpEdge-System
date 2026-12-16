#!/usr/bin/env python3
"""Persist the WATCH webhook from a termux-dialog JSON result file.

Prints booleans only; never prints the URL. Exit 0 only when saved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watch_observer import notify


def main(path: str) -> int:
    try:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("dialog_parse_failed: True")
        return 2
    if result.get("code") != 0:
        print("dialog_canceled: True")
        return 2
    url = (result.get("text") or "").strip()
    if not url.startswith("https://"):
        print("rejected_not_https: True")
        return 2

    op = ROOT / ".operator"
    op.mkdir(exist_ok=True)
    target = op / "watch_webhook_url"
    target.write_text(url, encoding="utf-8")
    target.chmod(0o600)

    watch = notify.resolve_watch_webhook()
    activation = ""
    try:
        activation = (ROOT / ".operator" / "discord_webhook_url").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        pass
    print("saved: True")
    print("watch_webhook_present:", bool(watch))
    print("is_https:", watch.startswith("https://"))
    print("distinct_from_activation:", bool(watch) and watch != activation)
    print("env_activation_ignored:", notify.resolve_watch_webhook(env={"DISCORD_WEBHOOK_URL": "x"}) == watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
