from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from accounting import ledger

ET = ledger.ET
NOW = dt.datetime(2026, 12, 16, 10, 50, tzinfo=ET)


def test_categories_are_the_five_required_classes():
    assert set(ledger.CATEGORIES) == {
        "activated_target_hits",
        "activated_failures",
        "unactivated_opportunities",
        "watch_observations",
        "opex_research",
    }


def test_append_is_isolated_to_one_category(tmp_path: Path):
    ledger.append_entry(
        tmp_path,
        "unactivated_opportunities",
        event_id="e1",
        session_date="2026-12-16",
        source_ref="outputs/2026-12-16_trade_card_monitor_state.json",
        summary="downside objective reached, no activation",
        now=NOW,
    )
    assert len(ledger.read_ledger(tmp_path, "unactivated_opportunities")) == 1
    # every other ledger stays empty -- no cross-contamination
    for category in ledger.CATEGORIES:
        if category != "unactivated_opportunities":
            assert ledger.read_ledger(tmp_path, category) == []
    assert ledger.summary(tmp_path)["unactivated_opportunities"] == 1


def test_entry_preserves_source_reference_and_schema(tmp_path: Path):
    entry = ledger.append_entry(
        tmp_path,
        "opex_research",
        event_id="opex-1",
        session_date="2026-12-16",
        source_ref="data/opex_observer/observations/x.json",
        summary="structural expiry observation",
        payload={"authority": "none"},
        now=NOW,
    )
    assert entry["schema"] == "sharpedge.accounting.v1"
    assert entry["source_ref"].startswith("data/opex_observer/")
    assert entry["payload"]["authority"] == "none"


def test_unknown_category_rejected(tmp_path: Path):
    with pytest.raises(ledger.AccountingError):
        ledger.append_entry(
            tmp_path,
            "activated_jackpot",
            event_id="x",
            session_date="2026-12-16",
            source_ref="r",
            summary="s",
            now=NOW,
        )


def test_event_ids_enables_idempotent_recording(tmp_path: Path):
    ledger.append_entry(tmp_path, "watch_observations", event_id="w1", session_date="2026-12-16",
                        source_ref="outputs/watch_observer/ledger.jsonl", summary="watch", now=NOW)
    assert "w1" in ledger.event_ids(tmp_path, "watch_observations")
    assert "w2" not in ledger.event_ids(tmp_path, "watch_observations")
