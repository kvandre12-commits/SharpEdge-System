from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))

from event_calendar import build_event_radar_live


def test_fomc_event_has_verified_time_and_official_source():
    radar = build_event_radar_live(today=dt.date(2026, 12, 9))

    fomc = next(event for event in radar["events_today"] if event["type"] == "fomc")
    assert fomc["time_et"] == "14:00"
    assert fomc["source_url"] == "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    assert radar["risk_window"] is True


def test_event_radar_includes_verified_huang_senate_hearing():
    radar = build_event_radar_live(today=dt.date(2026, 12, 3))

    hearing = next(
        event for event in radar["events_today"] if event["type"] == "policy"
    )
    assert hearing["label"] == "NVIDIA CEO Senate hearing"
    assert hearing["time_et"] == "10:00"
    assert hearing["ticker"] == "NVDA"
    assert hearing["source_url"].startswith("https://www.banking.senate.gov/")
    assert radar["risk_window"] is True
    assert "NVIDIA CEO Senate hearing" in radar["headline"]
