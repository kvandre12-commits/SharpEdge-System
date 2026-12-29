#!/usr/bin/env python3
"""Session supervisor for independent trade-card sidecars.

Starts receipt/advisory processes only. It does not import strategy modules,
read card contents, or own decision authority. Safe for a 15-minute Android
JobScheduler backstop; pid/date/cmdline checks prevent duplicate loops.

Discord demotion (operator decision): only the canonical VWAP QQQ/SMH
two-closes trade card (monitor_trade_card_activation.py) still posts to
Discord. The sidecars here keep running and writing their local receipts/
advisory logs, but no longer carry the --discord megaphone, so they fall
back to local termux notifications instead of posting to the channel. The
bounce advisory is no longer orchestrated at all (its module stays on disk
and is fully re-enableable).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
OPEN = dt.time(9, 30)
CLOSE = dt.time(16, 5)


def parse_now(value: str | None) -> dt.datetime:
    if value is None:
        return dt.datetime.now(ET)
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ET)
    return parsed.astimezone(ET)


def session_open(now: dt.datetime) -> bool:
    return now.weekday() < 5 and OPEN <= now.time() <= CLOSE


def process_alive(pidfile: Path, session: dt.date, script_name: str) -> bool:
    try:
        pid_text, date_text = pidfile.read_text(encoding="utf-8").split()[:2]
        pid = int(pid_text)
    except (OSError, ValueError, IndexError):
        return False
    if date_text != session.isoformat():
        return False
    try:
        os.kill(pid, 0)
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ProcessLookupError, PermissionError):
        return False
    return script_name in cmdline


def append_log(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def component_specs(session: dt.date) -> list[dict[str, object]]:
    stamp = session.isoformat()
    outputs = ROOT / "outputs"
    runtime = ROOT / "runtime_logs"
    return [
        {
            "name": "target_watcher",
            "script": "watch_trade_card_targets.py",
            "pidfile": outputs / "trade_card_target_watcher.pid",
            "stdout": runtime / "trade_card_target_watcher.stdout.log",
            "command": [
                "python3", str(ROOT / "scripts" / "watch_trade_card_targets.py"),
                "--date", stamp,
                "--canonical-state", str(outputs / f"{stamp}_trade_card_monitor_state.json"),
                "--state", str(outputs / f"{stamp}_target_watcher_state.json"),
                "--log", str(runtime / "trade_card_target_receipts.jsonl"),
            ],
        },
        {
            "name": "exhaustion_advisory",
            "script": "watch_exhaustion_advisory.py",
            "pidfile": outputs / "exhaustion_advisory.pid",
            "stdout": runtime / "exhaustion_advisory.stdout.log",
            "command": [
                "python3", str(ROOT / "scripts" / "watch_exhaustion_advisory.py"),
                "--date", stamp,
                "--signal", str(outputs / "signal.json"),
                "--state", str(outputs / f"{stamp}_exhaustion_advisory_state.json"),
                "--log", str(runtime / "exhaustion_advisories.jsonl"),
            ],
        },
    ]


def ensure_component(spec: dict[str, object], session: dt.date, dry_run: bool) -> dict:
    name = str(spec["name"])
    script = str(spec["script"])
    pidfile = Path(spec["pidfile"])
    command = [str(value) for value in spec["command"]]
    if process_alive(pidfile, session, script):
        return {"component": name, "result": "already_running"}
    script_path = ROOT / "scripts" / script
    if not script_path.is_file():
        return {
            "component": name,
            "result": "missing_prerequisite",
            "detail": f"missing script: {script_path}",
        }
    if dry_run:
        return {"component": name, "result": "dry_run", "command": command}
    stdout_path = Path(spec["stdout"])
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stream = stdout_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    except OSError as exc:
        return {"component": name, "result": "start_failed", "detail": str(exc)}
    finally:
        stream.close()
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(f"{proc.pid} {session.isoformat()}\n", encoding="utf-8")
    return {"component": name, "result": "started", "pid": proc.pid}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--now")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    now = parse_now(args.now)
    log_path = ROOT / "runtime_logs" / "trade_card_sidecar_dispatcher.jsonl"
    if not session_open(now):
        result = {"checked_at": now.isoformat(), "result": "outside_market_session", "components": []}
    else:
        components = [ensure_component(spec, now.date(), args.dry_run) for spec in component_specs(now.date())]
        result = {"checked_at": now.isoformat(), "result": "ok", "components": components}
    append_log(log_path, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
