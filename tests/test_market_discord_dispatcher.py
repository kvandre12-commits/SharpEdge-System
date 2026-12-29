import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from scripts.market_discord_dispatcher import (
    check_model_conditions,
    load_card,
    missing_live_prerequisites,
    session_open,
)

ET = ZoneInfo("America/New_York")


def stamp(weekday_date: str, hour: int, minute: int) -> dt.datetime:
    return dt.datetime.fromisoformat(f"{weekday_date}T{hour:02d}:{minute:02d}:00").replace(tzinfo=ET)


def test_session_gate_is_weekday_and_bounded():
    assert not session_open(stamp("2026-12-04", 9, 29))
    assert session_open(stamp("2026-12-04", 9, 30))
    assert session_open(stamp("2026-12-04", 16, 5))
    assert not session_open(stamp("2026-12-04", 16, 6))
    assert not session_open(stamp("2026-12-05", 12, 0))  # Saturday


def test_daily_card_requires_matching_date_and_numeric_levels(tmp_path: Path):
    card = tmp_path / "2026-12-04.json"
    card.write_text(json.dumps({
        "date": "2026-12-04", "pdl": 1, "pdc": 2.0,
        "pdh": 3, "downside_intermediate": 0.5,
    }))
    assert load_card(card, dt.date(2026, 12, 4))["pdc"] == 2.0

    with pytest.raises(ValueError, match="date"):
        load_card(card, dt.date(2026, 12, 7))


def test_boolean_is_not_accepted_as_a_price(tmp_path: Path):
    card = tmp_path / "card.json"
    card.write_text(json.dumps({
        "date": "2026-12-04", "pdl": True, "pdc": 2,
        "pdh": 3, "downside_intermediate": 1,
    }))
    with pytest.raises(ValueError, match="pdl"):
        load_card(card, dt.date(2026, 12, 4))


def test_live_prerequisites_are_present_after_b0727_restore():
    assert missing_live_prerequisites() == []


def test_model_condition_guard_accepts_clean_worktree(tmp_path: Path):
    clean, report = check_model_conditions(tmp_path / "guard.json")
    assert clean
    assert report["conditions_unchanged"] is True
    assert report["changed_files"] == []
