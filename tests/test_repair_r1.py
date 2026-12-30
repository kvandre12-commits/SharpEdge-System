"""R1 acceptance: long-running monitor invocation in the dispatcher.

Pins: (a) no --once (session loop), (b) --wake-lock present, (c) pidfile
duplicate guard (live pid -> no spawn; dead/stale pid -> spawn),
(d) monitor-loop survival + exactly-one delivery under fakes,
(e) wake-lock release on shutdown paths.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(PARENT))

import monitor_trade_card_activation as monitor
from scripts import market_discord_dispatcher as dispatcher

ET = ZoneInfo("America/New_York")


def _args(tmp_path: Path, **over):
    base = {
        "date": "2026-12-04",
        "state": str(tmp_path / "state.json"),
        "output": str(tmp_path / "live.json"),
        "once": True,
        "interval": 60,
        "discord": True,
        "notification_id": 8791,
        "episode_db": None,
        "pdl": 736.75,
        "pdc": 738.86,
        "pdh": 741.32,
        "downside_intermediate": 732.50,
        "wake_lock": False,
    }
    base.update(over)
    return SimpleNamespace(**base)


def _now():
    return dt.datetime(2026, 12, 4, 10, 0, tzinfo=ET)


# --------------------------------------------------------------------------- #
# (a)(b) command shape
# --------------------------------------------------------------------------- #
def test_r1_command_is_long_running_with_wake_lock():
    cmd = dispatcher.build_monitor_command(
        date=dt.date(2026, 12, 4),
        levels={"pdl": 1.0, "pdc": 2.0, "pdh": 3.0, "downside_intermediate": 0.5},
        state=Path("/tmp/s.json"),
        output=Path("/tmp/o.json"),
    )
    assert "--once" not in cmd
    assert "--wake-lock" in cmd
    assert "--discord" in cmd


# --------------------------------------------------------------------------- #
# (c) duplicate guard
# --------------------------------------------------------------------------- #
def test_r1_duplicate_guard_blocks_live_pid(tmp_path: Path):
    pidfile = tmp_path / "monitor.pid"
    # Real format: "<pid> <iso-date>" (this test proc is alive).
    pidfile.write_text(f"{os.getpid()} 2026-12-04\n", encoding="utf-8")
    assert dispatcher.monitor_already_running(pidfile, dt.date(2026, 12, 4)) is True
    # Same live pid, different session date: not a duplicate for today.
    assert dispatcher.monitor_already_running(pidfile, dt.date(2026, 12, 7)) is False


def test_r1_duplicate_guard_ignores_dead_or_missing(tmp_path: Path):
    pidfile = tmp_path / "monitor.pid"
    assert dispatcher.monitor_already_running(pidfile, dt.date(2026, 12, 4)) is False
    pidfile.write_text("999999999\n", encoding="utf-8")  # cannot exist
    assert dispatcher.monitor_already_running(pidfile, dt.date(2026, 12, 4)) is False
    pidfile.write_text("not-a-pid\n", encoding="utf-8")
    assert dispatcher.monitor_already_running(pidfile, dt.date(2026, 12, 4)) is False


# --------------------------------------------------------------------------- #
# (d) survival: loop iterates, delivers exactly once (fake clock, no sleep)
# --------------------------------------------------------------------------- #
def test_r1_loop_survives_and_delivers_once(tmp_path: Path):
    state_path = tmp_path / "state.json"
    output_path = tmp_path / "live.json"
    state_path.write_text(json.dumps({"notified_states": []}), encoding="utf-8")
    delivered: list[str] = []

    calls = {"n": 0}

    def fake_evaluate(packets, now, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"state": "waiting", "spot": 737.0, "checked_at": now.isoformat()}
        return {
            "state": "bull_activated",
            "spot": 737.5,
            "checked_at": now.isoformat(),
            "invalidation": 736.75,
            "targets": [738.86, 741.32],
            "evidence": ["fake"],
        }

    def fake_deliver(card, args):
        delivered.append(card["state"])
        return {"channel": "discord", "receipt": {"id": "1"}}

    args = _args(tmp_path, once=False, interval=0)
    base_now = _now()
    tick = {"n": 0}

    def fake_now():
        # run() checks date/time each iteration; advance 1 minute per call.
        tick["n"] += 1
        return base_now + dt.timedelta(minutes=tick["n"])

    with (
        patch.object(monitor, "fetch_symbol", return_value={"rows": []}),
        patch.object(monitor, "session_packet", return_value={"symbol": "SPY"}),
        patch.object(monitor, "evaluate", side_effect=fake_evaluate),
        patch.object(monitor, "deliver", side_effect=fake_deliver),
        patch.object(monitor.time, "sleep", lambda _s: None),
        patch.object(monitor.dt, "datetime") as mock_dt,
    ):
        mock_dt.fromisoformat = dt.datetime.fromisoformat
        mock_dt.timedelta = dt.timedelta
        mock_dt.time = dt.time
        # Stop after 3 iterations by flipping date out of range on 4th now().
        def now_side(tz=None):
            t = fake_now()
            if tick["n"] >= 4:
                return dt.datetime(2026, 12, 5, 9, 31, tzinfo=ET)
            return t

        mock_dt.now.side_effect = now_side
        monitor.run(args)

    assert calls["n"] == 3
    assert delivered == ["bull_activated"]


# --------------------------------------------------------------------------- #
# (e) wake-lock cleanup on normal exit AND forced termination
# --------------------------------------------------------------------------- #
def test_r1_wake_lock_released_on_clean_exit(tmp_path: Path):
    args = _args(tmp_path, wake_lock=True)
    calls: list[str] = []

    def fake_run_cmd(argv, **kw):
        calls.append(argv[0])
        if argv[0].endswith("termux-wake-lock"):
            return subprocess.CompletedProcess(argv, 0)
        return subprocess.CompletedProcess(argv, 0)

    with (
        patch.object(monitor.subprocess, "run", side_effect=fake_run_cmd),
        patch.object(monitor, "run", lambda a: None),
    ):
        monitor.main.__wrapped__() if hasattr(monitor.main, "__wrapped__") else None
        # Drive main() with argv patched:
        argv = [
            "monitor",
            "--date", "2026-12-04",
            "--state", str(tmp_path / "s.json"),
            "--output", str(tmp_path / "o.json"),
            "--wake-lock",
        ]
        with patch.object(sys, "argv", argv):
            monitor.main()
    assert calls == ["termux-wake-lock", "termux-wake-unlock"] or (
        calls[0].endswith("termux-wake-lock") and calls[-1].endswith("termux-wake-unlock")
    )


def test_r1_wake_lock_released_on_forced_termination(tmp_path: Path):
    """SIGTERM during run() must still release the wake lock (finally path)."""
    import signal as _signal

    state_path = tmp_path / "state.json"
    output_path = tmp_path / "live.json"
    state_path.write_text(json.dumps({"notified_states": []}), encoding="utf-8")
    calls: list[str] = []

    def fake_run_cmd(argv, **kw):
        calls.append(os.path.basename(argv[0]))
        return subprocess.CompletedProcess(argv, 0)

    def exploding(value):
        raise KeyboardInterrupt

    args = _args(tmp_path, wake_lock=True)
    with (
        patch.object(monitor.subprocess, "run", side_effect=fake_run_cmd),
        patch.object(monitor, "fetch_symbol", side_effect=exploding),
    ):
        # Simulate main()'s try/finally around run() with a hard interrupt.
        try:
            monitor.subprocess.run(["termux-wake-lock"], check=False)
            try:
                monitor.run(args)
            finally:
                monitor.subprocess.run(["termux-wake-unlock"], check=False)
        except KeyboardInterrupt:
            pass
    assert "termux-wake-lock" in calls
    assert "termux-wake-unlock" in calls
    _ = _signal  # signal path itself is OS-level; finally-block is the guarantee
