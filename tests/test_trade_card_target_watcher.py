from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import watch_trade_card_targets as watcher

import pytest

ET = ZoneInfo("America/New_York")
NOW = dt.datetime(2026, 12, 14, 12, 20, tzinfo=ET)


def canonical(*, notified=None):
    # Outcome-first fixture (2026-12-22): stored spot+invalidation define the
    # graded 1R primary (708.22 - 1.13 = 707.09); targets[0]=701.79 is now a
    # stretch structural level and must NOT fire the receipt by itself.
    return {
        "notified_states": ["bear_activated"] if notified is None else notified,
        "activations": {
            "bear": {
                "state": "bear_activated",
                "checked_at": "2026-12-14T10:55:47-05:00",
                "spot": 708.22,
                "targets": [701.79, 706.08],
                "invalidation": 709.35,
            }
        },
    }


def row(hour, minute, high, low, close):
    return {
        "time": dt.datetime(2026, 12, 14, hour, minute, tzinfo=ET),
        "high": high,
        "low": low,
        "close": close,
    }


def test_target_cross_emits_receipt_only_not_invalidation():
    event = watcher.target_event(
        canonical(), "bear", spot=702.20,
        rows=[row(12, 16, 702.0, 701.50, 701.80)], observed_at=NOW,
    )
    assert event is not None
    assert event["event"] == "target_hit_no_chase"
    assert event["target"] == pytest.approx(707.09)
    assert event["authority"] == "receipt_only"
    assert event["thesis_effect"] == "none"
    assert event["target_achievement_is_invalidation"] is False
    assert event["canonical_state_modified"] is False


def test_little_bounce_after_wick_still_observed():
    event = watcher.target_event(
        canonical(), "bear", spot=703.00,
        rows=[row(12, 16, 702.0, 701.20, 701.50), row(12, 20, 703.1, 702.2, 703.0)],
        observed_at=NOW,
    )
    assert event is not None
    assert event["post_activation_extreme"] == 701.2


def test_before_target_is_silent():
    # Outcome-first primary is 707.09; both rows stay above it => silent.
    assert watcher.target_event(
        canonical(), "bear", spot=708.00,
        rows=[row(12, 0, 709.0, 707.80, 708.0)], observed_at=NOW,
    ) is None


def test_unnotified_activation_is_silent():
    assert watcher.target_event(
        canonical(notified=[]), "bear", spot=700.0, rows=[], observed_at=NOW,
    ) is None


def test_legacy_completion_record_suppresses_duplicate():
    state = canonical(notified=["bear_activated", "bear_completed_no_chase"])
    assert watcher.target_event(state, "bear", spot=700.0, rows=[], observed_at=NOW) is None


def test_target_hit_message_explicitly_preserves_thesis():
    event = watcher.target_event(canonical(), "bear", spot=700.0, rows=[], observed_at=NOW)
    text = watcher.notification_text(event)
    assert "no chase" in text
    assert "does **not** invalidate" in text
    assert "canonical trade-card authority is unchanged" in text


def test_run_once_never_writes_canonical_state(tmp_path):
    canonical_path = tmp_path / "canonical.json"
    state_path = tmp_path / "target-state.json"
    log_path = tmp_path / "target.jsonl"
    canonical_path.write_text(json.dumps(canonical()), encoding="utf-8")
    before = hashlib.sha256(canonical_path.read_bytes()).hexdigest()
    args = SimpleNamespace(
        canonical_state=str(canonical_path), state=str(state_path), log=str(log_path),
        discord=True, notification_id=1,
    )
    with (
        patch.object(watcher, "fetch_spy", return_value=(700.0, [])),
        patch.object(watcher, "deliver", return_value={"channel": "test", "receipt": {}}),
    ):
        first = watcher.run_once(args, NOW)
        second = watcher.run_once(args, NOW + dt.timedelta(minutes=1))
    after = hashlib.sha256(canonical_path.read_bytes()).hexdigest()
    assert before == after
    assert len(first) == 1
    assert second == []
    own = json.loads(state_path.read_text())
    assert len(own["notified_receipts"]) == 1
    assert log_path.read_text().count("target_hit_no_chase") == 1
