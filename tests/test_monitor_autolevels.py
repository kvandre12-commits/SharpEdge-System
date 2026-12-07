"""The live monitor no longer hardcodes the day / levels.

These tests prove the de-hardcoding without hitting the network: explicit
levels are passed so resolve_args never calls the fetcher, and the pure
derivation helper is checked directly.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_trade_card_activation as mon  # noqa: E402

ET = ZoneInfo("America/New_York")

DAILY = [
    {"date": "2026-12-03", "high": 741.32, "low": 736.75, "close": 738.86},
    {"date": "2026-12-04", "high": 739.0, "low": 731.0, "close": 733.0},
]
INTRADAY = [
    {"minute_of_day": 300, "high": 732.50, "low": 730.00, "close": 731.00, "volume": 1000},
    {"minute_of_day": 540, "high": 737.44, "low": 729.69, "close": 737.00, "volume": 2000},
]


def test_derive_levels_from_bars():
    pdl, pdc, pdh, dsi = mon.derive_levels_from_bars(DAILY, INTRADAY, "2026-12-04")
    assert (pdl, pdc, pdh) == (736.75, 738.86, 741.32)  # prior completed session
    assert dsi == 732.50  # overnight balance high


def test_resolve_args_defaults_date_and_paths_without_fetch():
    args = mon.parser().parse_args(
        ["--pdl", "1", "--pdc", "2", "--pdh", "3", "--downside-intermediate", "0.5"]
    )
    assert args.date == "" and args.output == "" and args.state == ""
    resolved = mon.resolve_args(args)  # all levels explicit -> no network

    assert resolved.date == dt.datetime.now(ET).date().isoformat()
    assert resolved.output == f"outputs/{resolved.date}_trade_card_live.json"
    assert resolved.state == f"outputs/{resolved.date}_trade_card_monitor_state.json"
    # explicit levels preserved, not overwritten by a frozen default
    assert (resolved.pdl, resolved.pdc, resolved.pdh, resolved.downside_intermediate) == (
        1.0, 2.0, 3.0, 0.5,
    )


def test_resolve_args_keeps_explicit_date():
    args = mon.parser().parse_args(
        ["--date", "2026-12-04", "--pdl", "1", "--pdc", "2", "--pdh", "3",
         "--downside-intermediate", "0.5"]
    )
    resolved = mon.resolve_args(args)
    assert resolved.date == "2026-12-04"
    assert resolved.output == "outputs/2026-12-04_trade_card_live.json"


def test_defaults_are_no_longer_frozen():
    # The old frozen-day defaults are gone: nothing is pre-filled.
    args = mon.parser().parse_args([])
    assert args.date == ""
    assert args.pdl is None and args.pdc is None
    assert args.pdh is None and args.downside_intermediate is None
