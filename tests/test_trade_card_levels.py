"""Offline tests for deterministic trade-card level derivation."""

from __future__ import annotations

import calendar
import datetime as dt
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from trade_card_levels import (  # noqa: E402
    build_reference_map,
    parse_daily_bars,
    premarket_levels,
    prior_session_levels,
)


def _daily(date, high, low, close):
    return {"date": date, "high": high, "low": low, "close": close}


def _row(minute_of_day, high, low, close):
    return {
        "minute_of_day": minute_of_day,
        "high": high,
        "low": low,
        "close": close,
        "volume": 1000,
    }


def test_prior_session_skips_todays_forming_bar():
    # Yahoo's daily range includes today's in-progress bar. We must read the
    # last COMPLETED session, not today's partial candle (the off-by-one bug).
    bars = [
        _daily("2026-12-02", 740.0, 730.0, 738.0),
        _daily("2026-12-03", 741.32, 736.75, 738.86),  # the real prior day
        _daily("2026-12-04", 739.00, 731.00, 733.00),  # TODAY, still forming
    ]
    levels = prior_session_levels(bars, "2026-12-04")
    assert levels["prior_session_date"] == "2026-12-03"
    assert levels["PDH"] == 741.32
    assert levels["PDL"] == 736.75
    assert levels["PDC"] == 738.86


def test_prior_session_none_when_no_history():
    bars = [_daily("2026-12-04", 739.0, 731.0, 733.0)]
    assert prior_session_levels(bars, "2026-12-04") is None


def test_overnight_balance_high_is_pre_catalyst_high():
    # Early balance tops at 732.50 before the 08:30 push drives premarket to
    # 735.81 -> balance high (downside rail) must be the EARLY high, not the max.
    rows = [
        _row(300, 732.50, 730.00, 731.00),  # 05:00 ET, early balance
        _row(420, 732.40, 729.69, 730.50),  # 07:00 ET, still in balance (pm low)
        _row(540, 735.81, 733.00, 735.00),  # 09:00 ET, post-cutoff push (ignored)
    ]
    pm = premarket_levels(rows, balance_cutoff_min=480)
    assert pm["premarket_high"] == 735.81           # overall premarket high
    assert pm["premarket_low"] == 729.69            # overall premarket low
    assert pm["overnight_balance_high"] == 732.50   # early window only


def test_build_reference_map_ties_it_together():
    bars = [
        _daily("2026-12-03", 741.32, 736.75, 738.86),
        _daily("2026-12-04", 739.0, 731.0, 733.0),
    ]
    rows = [
        _row(300, 732.50, 730.00, 731.00),  # 05:00 ET early balance (high 732.50)
        _row(540, 737.44, 729.69, 737.00),  # 09:00 ET push above PDL (post-cutoff)
    ]
    ref = build_reference_map(bars, rows, "2026-12-04", balance_cutoff_min=480)
    assert ref["PDH"] == 741.32 and ref["PDL"] == 736.75 and ref["PDC"] == 738.86
    assert ref["prior_session_date"] == "2026-12-03"
    assert ref["gap_target"] == 738.86 and ref["upper_target"] == 741.32
    assert ref["premarket_high"] == 737.44 and ref["premarket_low"] == 729.69
    assert ref["bull_gate"] == 737.44            # max(premarket_high, PDL)
    assert ref["downside_intermediate"] == 732.50  # overnight balance high (early)


def test_build_reference_map_requires_prior_session():
    bars = [_daily("2026-12-04", 739.0, 731.0, 733.0)]
    rows = [_row(300, 732.5, 730.0, 731.0)]
    with pytest.raises(ValueError):
        build_reference_map(bars, rows, "2026-12-04")


def test_parse_daily_bars_drops_null_close():
    def epoch(date_iso):
        d = dt.date.fromisoformat(date_iso)
        return calendar.timegm(dt.datetime(d.year, d.month, d.day).timetuple())

    chart_result = {
        "meta": {"gmtoffset": 0},
        "timestamp": [epoch("2026-12-03"), epoch("2026-12-04")],
        "indicators": {
            "quote": [
                {
                    "high": [741.32, None],
                    "low": [736.75, None],
                    "close": [738.86, None],  # today's bar not formed yet
                }
            ]
        },
    }
    bars = parse_daily_bars(chart_result)
    assert len(bars) == 1
    assert bars[0]["date"] == "2026-12-03"
    assert bars[0]["close"] == 738.86
