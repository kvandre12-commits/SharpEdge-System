#!/usr/bin/env python3
"""Run the existing Discord trade-card monitor only during the US market session.

Designed for Android JobScheduler: one bounded invocation every 15 minutes, not
a fragile always-resident daemon. A fresh date-keyed card config is mandatory;
missing or stale configuration is a safe no-op.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
MORNING_START = dt.time(7, 0)
OPEN = dt.time(9, 30)
CLOSE = dt.time(16, 5)
REQUIRED_LEVELS = ("pdl", "pdc", "pdh", "downside_intermediate")
ROOT = Path(__file__).resolve().parents[1]


def parse_now(value: str | None) -> dt.datetime:
    if value is None:
        return dt.datetime.now(ET)
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ET)
    return parsed.astimezone(ET)


def session_open(now: dt.datetime) -> bool:
    return now.weekday() < 5 and OPEN <= now.time() <= CLOSE


def load_card(path: Path, expected_date: dt.date) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("date") != expected_date.isoformat():
        raise ValueError("card date does not match today's ET date")
    levels: dict[str, float] = {}
    for name in REQUIRED_LEVELS:
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        levels[name] = float(value)
    return levels


def append_log(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def build_daily_card(now: dt.datetime, config_dir: Path) -> tuple[bool, dict]:
    """Create/send today's morning card once; retries remain safe and deduped."""
    completed = subprocess.run(
        [
            "python3", str(ROOT / "scripts" / "build_daily_discord_card.py"),
            "--now", now.isoformat(), "--output-dir", str(config_dir),
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError:
        result = {"result": "error", "reason": completed.stderr.strip() or "daily builder returned invalid output"}
    return completed.returncode == 0, result


def check_model_conditions(report_path: Path) -> tuple[bool, dict]:
    """Compare live decision semantics to committed HEAD before any alert run."""
    completed = subprocess.run(
        ["python3", str(ROOT / "scripts" / "model_condition_fingerprint.py"),
         "--write", str(report_path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        report = {"conditions_unchanged": False, "reason": "guard_report_unavailable"}
    return completed.returncode == 0 and report.get("conditions_unchanged") is True, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--now", help="ISO timestamp override for deterministic tests")
    parser.add_argument("--config-dir", default=str(ROOT / "data" / "market_discord"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    now = parse_now(args.now)
    log_path = ROOT / "runtime_logs" / "market_discord_dispatcher.jsonl"
    base = {"checked_at": now.isoformat(), "date": now.date().isoformat()}
    config_dir = Path(args.config_dir)

    if now.weekday() < 5 and now.time() >= MORNING_START and not args.dry_run:
        built, build_result = build_daily_card(now, config_dir)
        if not built:
            append_log(log_path, {**base, "result": "daily_card_build_failed", "detail": build_result})
            return 4
        if build_result.get("result") == "sent":
            append_log(log_path, {**base, "result": "daily_card_sent"})

    if not session_open(now):
        append_log(log_path, {**base, "result": "outside_market_session"})
        return 0

    config = config_dir / f"{now.date().isoformat()}.json"
    if not config.is_file():
        append_log(log_path, {**base, "result": "no_fresh_daily_card"})
        return 0

    try:
        levels = load_card(config, now.date())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        append_log(log_path, {**base, "result": "invalid_daily_card", "reason": str(exc)})
        return 2

    guard_path = ROOT / "outputs" / "model_condition_comparison.json"
    conditions_clean, guard = check_model_conditions(guard_path)
    if not conditions_clean:
        append_log(log_path, {
            **base, "result": "model_condition_drift_blocked",
            "changed_files": guard.get("changed_files", []),
        })
        return 3

    state = ROOT / "outputs" / f"{now.date().isoformat()}_trade_card_monitor_state.json"
    output = ROOT / "outputs" / f"{now.date().isoformat()}_trade_card_live.json"
    command = [
        "python3", str(ROOT / "scripts" / "monitor_trade_card_activation.py"),
        "--date", now.date().isoformat(),
        "--pdl", str(levels["pdl"]),
        "--pdc", str(levels["pdc"]),
        "--pdh", str(levels["pdh"]),
        "--downside-intermediate", str(levels["downside_intermediate"]),
        "--state", str(state), "--output", str(output), "--discord", "--once",
    ]
    if args.dry_run:
        append_log(log_path, {**base, "result": "dry_run", "command": command})
        print(json.dumps({"result": "dry_run", "command": command}, indent=2))
        return 0

    completed = subprocess.run(command, cwd=ROOT, check=False)
    append_log(log_path, {**base, "result": "monitor_complete", "exit_code": completed.returncode})
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
