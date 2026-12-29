from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import trade_card_sidecar_dispatcher as dispatcher

ET = ZoneInfo("America/New_York")


def test_component_specs_have_separate_state_logs_and_scripts():
    specs = dispatcher.component_specs(dt.date(2026, 12, 14))
    assert [item["name"] for item in specs] == ["target_watcher", "exhaustion_advisory"]
    commands = [item["command"] for item in specs]
    assert "watch_trade_card_targets.py" in commands[0][1]
    assert "watch_exhaustion_advisory.py" in commands[1][1]
    assert commands[0][commands[0].index("--state") + 1] != commands[1][commands[1].index("--state") + 1]
    assert commands[0][commands[0].index("--log") + 1] != commands[1][commands[1].index("--log") + 1]


def test_sidecars_are_demoted_from_discord():
    # Operator decision: only the canonical VWAP QQQ/SMH monitor posts to
    # Discord. Sidecars keep running + logging receipts but must not carry
    # the --discord megaphone.
    specs = dispatcher.component_specs(dt.date(2026, 12, 14))
    for spec in specs:
        assert "--discord" not in spec["command"], f"{spec['name']} still posts to Discord"
    assert "bounce_advisory" not in [spec["name"] for spec in specs]


def test_dry_run_never_starts_process(tmp_path):
    spec = dispatcher.component_specs(dt.date(2026, 12, 14))[0]
    spec["pidfile"] = tmp_path / "pid"
    with patch.object(dispatcher, "process_alive", return_value=False), patch.object(dispatcher.subprocess, "Popen") as popen:
        result = dispatcher.ensure_component(spec, dt.date(2026, 12, 14), True)
    assert result["result"] == "dry_run"
    popen.assert_not_called()


def test_live_pid_is_not_duplicated(tmp_path):
    spec = dispatcher.component_specs(dt.date(2026, 12, 14))[0]
    spec["pidfile"] = tmp_path / "pid"
    with patch.object(dispatcher, "process_alive", return_value=True), patch.object(dispatcher.subprocess, "Popen") as popen:
        result = dispatcher.ensure_component(spec, dt.date(2026, 12, 14), False)
    assert result["result"] == "already_running"
    popen.assert_not_called()


def test_session_gate():
    assert dispatcher.session_open(dt.datetime(2026, 12, 14, 10, 0, tzinfo=ET))
    assert not dispatcher.session_open(dt.datetime(2026, 12, 14, 16, 6, tzinfo=ET))
    assert not dispatcher.session_open(dt.datetime(2026, 12, 19, 10, 0, tzinfo=ET))


def test_missing_script_fails_closed_without_spawning(tmp_path):
    spec = dispatcher.component_specs(dt.date(2026, 12, 14))[0]
    spec["script"] = "definitely_missing_sidecar.py"
    spec["pidfile"] = tmp_path / "pid"
    with patch.object(dispatcher, "process_alive", return_value=False), patch.object(dispatcher.subprocess, "Popen") as popen:
        result = dispatcher.ensure_component(spec, dt.date(2026, 12, 14), False)
    assert result["result"] == "missing_prerequisite"
    popen.assert_not_called()
    assert not spec["pidfile"].exists()


def test_job_entrypoint_starts_sidecars_before_canonical():
    text = (ROOT / "ops" / "run_market_discord_once.sh").read_text()
    assert text.index("trade_card_sidecar_dispatcher.py") < text.index("market_discord_dispatcher.py")
    assert "|| true" in text  # sidecar failure cannot gate canonical card
