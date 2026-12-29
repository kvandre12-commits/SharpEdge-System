from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import watch_exhaustion_advisory as advisory

ET = ZoneInfo("America/New_York")
NOW = dt.datetime(2026, 12, 14, 10, 56, tzinfo=ET)


def conviction(score=68, gate="EMERGING", bias="CALLS", fresh="fresh_actionable_setup"):
    return {
        "setup_conviction_score": score,
        "setup_gate": gate,
        "bias": bias,
        "setup_tag": "DOWNSIDE EXHAUSTION",
        "reason": "at day lows + momentum fading",
        "fresh_setup_evidence": {"status": fresh},
    }


def live_signal(**overrides):
    value = {
        "ts": "2026-12-14T10:55:30-05:00",
        "spot": 708.2,
        "vwap": 709.3,
        "trade_permission": {
            "trade_gate": "BLOCK",
            "bias": "NEUTRAL",
            "setup_conviction": conviction(),
        },
    }
    value.update(overrides)
    return value


def archived_receipt():
    return {
        "ts": "2026-12-14T10:56:07-05:00",
        "gate": "BLOCK",
        "bias": "NEUTRAL",
        "setup_conviction": conviction(),
    }


def test_live_signal_emits_advisory_only():
    event = advisory.advisory_decision(live_signal(), NOW)
    assert event is not None
    assert event["event"] == "exhaustion_watch"
    assert event["authority"] == "advisory_only"
    assert event["trade_card_effect"] == "none"
    assert event["canonical_trade_card_read"] is False
    assert event["canonical_trade_card_modified"] is False


def test_archived_permission_receipt_replays_same_rule():
    event = advisory.advisory_decision(archived_receipt(), NOW, enforce_freshness=False)
    assert event is not None
    assert event["setup_score"] == 68
    assert event["watch_direction"] == "up"


def test_stale_signal_is_silent_live():
    old = live_signal(ts="2026-12-14T10:00:00-05:00")
    assert advisory.advisory_decision(old, NOW) is None


def test_threshold_and_gate_are_extracted_unchanged():
    low = live_signal()
    low["trade_permission"]["setup_conviction"] = conviction(score=59)
    assert advisory.advisory_decision(low, NOW) is None
    watch = live_signal()
    watch["trade_permission"]["setup_conviction"] = conviction(gate="WATCH")
    assert advisory.advisory_decision(watch, NOW) is None
    open_gate = live_signal()
    open_gate["trade_permission"]["trade_gate"] = "GO"
    assert advisory.advisory_decision(open_gate, NOW) is None


def test_message_cannot_be_mistaken_for_trade_authority():
    event = advisory.advisory_decision(live_signal(), NOW)
    text = advisory.notification_text(event)
    assert "not a GO" in text
    assert "Independent advisory only" in text
    assert "canonical trade-card authority is unchanged" in text


def test_run_once_dedupes_in_own_state(tmp_path):
    signal = tmp_path / "signal.json"
    state = tmp_path / "state.json"
    log = tmp_path / "log.jsonl"
    signal.write_text(json.dumps(live_signal()), encoding="utf-8")
    args = SimpleNamespace(
        signal=str(signal), state=str(state), log=str(log), discord=True, notification_id=2,
    )
    with patch.object(advisory, "deliver", return_value={"channel": "test", "receipt": {}}):
        first = advisory.run_once(args, NOW)
        second = advisory.run_once(args, NOW + dt.timedelta(minutes=1))
    assert len(first) == 1
    assert second == []
    own = json.loads(state.read_text())
    assert len(own["notified_signatures"]) == 1
    assert len(log.read_text().splitlines()) == 1


def test_module_has_no_canonical_trade_card_path_or_import():
    source = (ROOT / "scripts" / "watch_exhaustion_advisory.py").read_text()
    assert "monitor_trade_card_activation" not in source
    assert "canonical-state" not in source
