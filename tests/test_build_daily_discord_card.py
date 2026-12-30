from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from scripts.build_daily_discord_card import (
    build_once,
    card_payload,
    completed_daily_row,
    election_cycle,
    latest_fvg,
    render_discord,
    signal_line,
)

ET = ZoneInfo("America/New_York")


def row(day: int, hour: int, *, high: float, low: float, open_: float = 100, close: float = 100):
    when = dt.datetime(2026, 12, day, hour, 30, tzinfo=ET)
    return {"time": when, "date": when.date(), "open": open_, "high": high, "low": low, "close": close}


def snapshot() -> dict:
    return {
        symbol: {
            "date": "2026-12-04", "open": 100.0, "high": 103.0,
            "low": 98.0, "close": 102.0,
            "fvg": {"kind": "bull", "bottom": 100.0, "top": 101.0,
                    "size_pct": 0.995, "filled": False, "formed_at": "x"},
        }
        for symbol in ("SPY", "NVDA", "WMT")
    }


def test_completed_daily_row_excludes_partial_today():
    rows = [row(4, 16, high=10, low=8), row(7, 10, high=12, low=9)]
    assert completed_daily_row(rows, dt.date(2026, 12, 7))["date"] == dt.date(2026, 12, 4)


def test_latest_fvg_never_crosses_sessions_and_tracks_fill():
    rows = [
        row(3, 9, high=100, low=99), row(3, 10, high=101, low=100), row(3, 11, high=103, low=102),
        row(3, 12, high=104, low=99),
        row(4, 9, high=110, low=109), row(4, 10, high=111, low=110),
    ]
    gap = latest_fvg(rows)
    assert gap is not None
    assert gap["kind"] == "bull"
    assert gap["bottom"] == 100
    assert gap["top"] == 102
    assert gap["filled"] is True


def test_election_cycle_labels_are_deterministic():
    assert election_cycle(2026) == "midterm election year"
    assert election_cycle(2027) == "pre-election year"
    assert election_cycle(2028) == "presidential election year"


def test_payload_and_message_are_honest_about_coverage():
    card = card_payload(dt.date(2026, 12, 7), snapshot())
    message = render_discord(card)
    assert card["pdl"] == 98.0
    assert card["pdc"] == 102.0
    assert card["pdh"] == 103.0
    assert "SPY prior OHLC" in message
    assert "NVDA prior OHLC" in message
    assert "WMT prior OHLC" in message
    assert "JOLTS" in message
    assert "07:30-09:25" in message
    assert "WMT must be confirmed" in message
    assert card["extended_options"]["order_type"] == "limit"
    assert card["extended_options"]["requires_app_eligibility_check"] == ["WMT"]
    assert "human decides" in message


def test_build_once_dedupes_discord_delivery(tmp_path: Path):
    now = dt.datetime(2026, 12, 7, 7, 30, tzinfo=ET)
    with (
        patch("scripts.build_daily_discord_card.market_snapshot", return_value=snapshot()),
        patch("scripts.build_daily_discord_card.send_discord", return_value={"id": "123"}) as sender,
    ):
        first = build_once(now, tmp_path)
        second = build_once(now, tmp_path)
    assert first["result"] == "sent"
    assert second["result"] == "already_sent"
    sender.assert_called_once()
    stored = json.loads((tmp_path / "2026-12-07.json").read_text())
    assert stored["schema"] == "sharpedge.daily_acknowledgment.v1"


def test_build_once_no_discord_writes_levels_but_never_posts(tmp_path: Path):
    # Demotion contract: the canonical VWAP QQQ/SMH monitor depends on this
    # levels JSON, so it must still be written even when the card is demoted
    # from Discord. No post, no receipt.
    now = dt.datetime(2026, 12, 7, 7, 30, tzinfo=ET)
    with (
        patch("scripts.build_daily_discord_card.market_snapshot", return_value=snapshot()),
        patch("scripts.build_daily_discord_card.send_discord", return_value={"id": "123"}) as sender,
    ):
        result = build_once(now, tmp_path, post=False)
    assert result["result"] == "built_no_discord"
    sender.assert_not_called()
    stored = json.loads((tmp_path / "2026-12-07.json").read_text())
    assert stored["pdl"] == 98.0
    assert not (tmp_path / "2026-12-07.discord.json").exists()


def test_signal_line_stamps_gate_score_conviction_and_vol(tmp_path: Path):
    signal = tmp_path / "signal.json"
    signal.write_text(json.dumps({
        "ts": "2026-12-30T11:56:09-05:00",
        "trade_permission": {
            "trade_gate": "BLOCK",
            "trade_permission_score": 53,
            "bias": "PUTS",
            "setup_conviction": {"setup_conviction_score": 68, "setup_gate": "EMERGING"},
        },
        "volatility_structure": {"volatility_state": "squeeze"},
        "permission_score_trend": {"delta": 1},
    }))
    stamp = signal_line(signal)
    assert stamp == (
        "gate BLOCK | score 53 | bias PUTS | conviction 68 (EMERGING)"
        " | vol squeeze | trend +1 | signal 2026-12-30T11:56:09-05:00"
    )


def test_signal_line_fail_soft_on_missing_or_bad_file(tmp_path: Path):
    assert signal_line(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert signal_line(bad) is None
