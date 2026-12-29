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
import os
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
            # Re-enabled by operator (2026-12-17): the morning acknowledgment
            # card posts to Discord again. The levels JSON the canonical VWAP
            # QQQ/SMH monitor depends on is still produced as before.
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError:
        result = {"result": "error", "reason": completed.stderr.strip() or "daily builder returned invalid output"}
    return completed.returncode == 0, result


def check_levels_freshness(session_date: dt.date, config_dir: Path) -> tuple[bool, dict]:
    """Fail-closed pre-arm guard: verify card levels against prior-session truth.

    The standalone checker posts its deduplicated FRESH/STALE/UNVERIFIED verdict
    to Discord. A nonzero exit prevents the activation monitor from arming.
    Neither this dispatcher nor the checker modifies the frozen spine.
    """
    completed = subprocess.run(
        [
            "python3", str(ROOT / "scripts" / "check_levels_freshness.py"),
            "--date", session_date.isoformat(), "--card-dir", str(config_dir),
            "--db", str(ROOT / "data" / "spy_truth.db"),
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    detail = {
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout.strip()[-500:],
        "stderr_tail": completed.stderr.strip()[-500:],
    }
    return completed.returncode == 0, detail


def monitor_already_running(pidfile: Path, session_date: dt.date) -> bool:
    """True iff a previous session loop for this date is still alive (R1).

    Pidfile format: "<pid> <iso-date>". A pidfile for another date, a dead
    pid, or an unreadable file all mean "not running" — the 15-minute job
    backstop respawns the loop, so a false negative costs at most one
    duplicate cycle that dedup-by-state absorbs.
    """
    try:
        parts = pidfile.read_text(encoding="utf-8").split()
        pid = int(parts[0])
        stamp = parts[1] if len(parts) > 1 else ""
    except (OSError, ValueError, IndexError):
        return False
    if stamp != session_date.isoformat():
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return False
    return True


def build_monitor_command(
    *, date: dt.date, levels: dict[str, float], state: Path, output: Path
) -> list[str]:
    """Long-running monitor invocation (R1).

    No --once: the monitor's own session loop (60s default, self-breaks
    after 16:05 ET) runs for the session. The 15-minute JobScheduler firing
    remains the respawn backstop if Android kills the loop; worst case
    therefore equals the pre-R1 cadence, never worse.
    """
    return [
        "python3", str(ROOT / "scripts" / "monitor_trade_card_activation.py"),
        "--date", date.isoformat(),
        "--pdl", str(levels["pdl"]),
        "--pdc", str(levels["pdc"]),
        "--pdh", str(levels["pdh"]),
        "--downside-intermediate", str(levels["downside_intermediate"]),
        "--state", str(state), "--output", str(output), "--discord", "--wake-lock",
    ]


def _backfill_yesterday(log_path: Path, base: dict) -> None:
    """Settle the previous weekday's episodes (R3a). Idempotent, fail-soft."""
    import sys as _sys

    if str(ROOT / "scripts") not in _sys.path:
        _sys.path.insert(0, str(ROOT / "scripts"))
    import episode_ledger

    yesterday = (dt.date.today() - dt.timedelta(days=1))
    while yesterday.weekday() >= 5:
        yesterday -= dt.timedelta(days=1)
    updated = episode_ledger.settle_session_from_feed(
        ROOT / "data" / "spy_truth.db", yesterday
    )
    append_log(log_path, {**base, "result": "settlement_backfill", "session": yesterday.isoformat(), "updated": updated})


def missing_live_prerequisites() -> list[str]:
    """Return canonical monitor files that must exist before arming/alerting."""
    required = (
        ROOT / "scripts" / "monitor_trade_card_activation.py",
        ROOT / "scripts" / "episode_ledger.py",
        ROOT / "scripts" / "outcome_first_targets.py",
        ROOT / "scripts" / "send_trade_card_to_discord.py",
    )
    return [str(path) for path in required if not path.is_file()]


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
        if build_result.get("result") in ("sent", "built_no_discord"):
            append_log(log_path, {**base, "result": "daily_card_" + build_result["result"]})
        # R3a: settle yesterday's episodes the monitor no longer presents.
        # Fail-soft: grading trouble must never block today's card/session.
        try:
            _backfill_yesterday(log_path, base)
        except Exception as exc:  # pragma: no cover - defensive
            append_log(log_path, {**base, "result": "settlement_backfill_failed", "detail": str(exc)})

    if not session_open(now):
        append_log(log_path, {**base, "result": "outside_market_session"})
        return 0

    config = config_dir / f"{now.date().isoformat()}.json"
    if not config.is_file():
        append_log(log_path, {**base, "result": "no_fresh_daily_card"})
        return 0

    levels_fresh, freshness_detail = check_levels_freshness(now.date(), config_dir)
    if not levels_fresh:
        append_log(log_path, {**base, "result": "levels_freshness_blocked", "detail": freshness_detail})
        return 5
    append_log(log_path, {**base, "result": "levels_freshness_passed"})

    try:
        levels = load_card(config, now.date())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        append_log(log_path, {**base, "result": "invalid_daily_card", "reason": str(exc)})
        return 2

    missing = missing_live_prerequisites()
    if missing:
        append_log(log_path, {
            **base,
            "result": "missing_live_prerequisites_blocked",
            "missing_files": missing,
        })
        return 6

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
    command = build_monitor_command(date=now.date(), levels=levels, state=state, output=output)
    if args.dry_run:
        append_log(log_path, {**base, "result": "dry_run", "command": command})
        print(json.dumps({"result": "dry_run", "command": command}, indent=2))
        return 0

    # R1: the monitor now runs its own session loop. The pidfile prevents a
    # second firing from spawning a duplicate loop on the same state files.
    # Stale/dead pidfiles fall through and respawn (JobScheduler backstop).
    pidfile = ROOT / "outputs" / "trade_card_monitor.pid"
    if monitor_already_running(pidfile, now.date()):
        append_log(log_path, {**base, "result": "monitor_already_running"})
        return 0
    proc = subprocess.Popen(command, cwd=ROOT)
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(f"{proc.pid} {now.date().isoformat()}\n", encoding="utf-8")
    append_log(log_path, {**base, "result": "monitor_started", "pid": proc.pid})
    return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
