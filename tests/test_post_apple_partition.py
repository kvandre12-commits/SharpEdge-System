"""Post-AAPL partition: inactive window = zero session fetches.

- Inactive (historical anchor resolves inactive): fetcher (session
  snapshots) must never be called; mode/headline/trades match the live
  path's inactive output; live fields honestly unavailable.
- Active: original live path runs (snapshots fetched, ranking as before).
- No historical anchor: falls through to the live path unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cockpit"))

import post_apple_rotation as par  # noqa: E402


def _study(tmp_path: Path) -> Path:
    study = {
        "symbols": ["AAPL", "NVDA", "QQQ", "SPY"],
        "generated_at_utc": "2026-08-01T22:28:24+00:00",
        "assumption": "AAPL reports after close; reaction day is next trading session.",
        "summaries": {
            s: {
                "reaction_opened_below_prior_close": {
                    "count": 18,
                    "median_return_5d_pct": 1.2,
                    "return_5d_positive_pct": 61.0,
                    "median_return_3d_pct": 0.8,
                    "median_consecutive_lower_opens_from_reaction": 2.0,
                }
            }
            for s in ["AAPL", "NVDA", "QQQ", "SPY"]
        },
    }
    p = tmp_path / "study.json"
    p.write_text(json.dumps(study), encoding="utf-8")
    return p


def _daily(dates):
    return [
        {"date": d, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1}
        for d in dates
    ]


def _exploding_fetcher(symbol):
    raise AssertionError(f"session fetcher must not run in inactive partition (got {symbol})")


def test_inactive_window_zero_fetches(tmp_path: Path) -> None:
    study = _study(tmp_path)
    # Earnings 2026-07-30, reaction 2026-07-31 lower-open, then ~105 sessions
    # later => far outside the 5-session window => inactive.
    import datetime as _dt

    _d0 = _dt.date(2026, 7, 31)
    _dates = ["2026-07-30"] + [
        (_d0 + _dt.timedelta(days=i)).isoformat() for i in range(0, 150, 1)
    ]
    # keep only weekday-ish daily steps (index adjacency is what matters)
    hist = _daily(_dates)
    hist[1] = {**hist[1], "open": 99.0}  # reaction lower-open vs prior close 100.5

    def hist_fetcher(symbol):
        assert symbol == "AAPL"
        return [dict(r) for r in hist], {"provider": "db:bars_daily"}

    out = par.build_post_apple_rotation_live(
        study_path=study,
        fetcher=_exploding_fetcher,
        daily_fetcher=_exploding_fetcher,
        historical_fetcher=hist_fetcher,
        earnings_dates=["2026-07-30"],
    )
    assert out["mode"] == "inactive_window"
    assert out["partition"] == "historical_inactive_zero_fetch"
    assert out["today_trades"] == []
    assert out["verified_window"]["active"] is False
    assert len(out["leaderboard"]) == 3
    row = out["leaderboard"][0]
    assert row["live_available"] is False
    assert row["live_day_change_pct"] is None
    assert row["actionable_today"] is False
    assert out["benchmarks"] == {"AAPL": {}, "QQQ": {}, "SPY": {}}


def test_active_window_takes_live_path(tmp_path: Path) -> None:
    study = _study(tmp_path)
    # Followthrough series: earnings, reaction (lower open), then 1 session later.
    series = _daily(["2026-07-30", "2026-07-31", "2026-08-03"])
    series[0] = {**series[0], "close": 100.5}
    series[1] = {**series[1], "open": 99.0, "close": 99.5}
    series[2] = {**series[2], "open": 100.0, "close": 101.0}

    def hist_fetcher(symbol):
        return [dict(r) for r in series], {"provider": "db:bars_daily"}

    def daily_fetcher(symbol):
        return [dict(r) for r in series], {"provider": "yahoo"}

    def session_fetcher(symbol):
        rows = [
            {"date": "2026-08-03", "open": 100.0, "high": 102.0, "low": 99.5,
             "close": 101.5, "volume": 10}
        ]
        return rows, {"chart_previous_close": 99.5}

    out = par.build_post_apple_rotation_live(
        study_path=study,
        fetcher=session_fetcher,
        daily_fetcher=daily_fetcher,
        historical_fetcher=hist_fetcher,
        earnings_dates=["2026-07-30"],
    )
    assert out["verified_window"]["active"] is True
    assert "partition" not in out
    assert out["leaderboard"][0]["live_available"] is True


def test_no_historical_anchor_falls_through_to_live(tmp_path: Path) -> None:
    study = _study(tmp_path)
    series = _daily(["2026-07-30", "2026-07-31", "2026-08-03"])
    series[1] = {**series[1], "open": 99.0, "close": 99.5}

    def empty_hist(symbol):
        return [], {"available": False}

    def daily_fetcher(symbol):
        return [dict(r) for r in series], {"provider": "yahoo"}

    def session_fetcher(symbol):
        return (
            [{"date": "2026-08-03", "open": 100.0, "high": 102.0, "low": 99.5,
              "close": 101.5, "volume": 10}],
            {"chart_previous_close": 99.5},
        )

    out = par.build_post_apple_rotation_live(
        study_path=study,
        fetcher=session_fetcher,
        daily_fetcher=daily_fetcher,
        historical_fetcher=empty_hist,
        earnings_dates=["2026-07-30"],
    )
    # Live path ran; window resolved from live session anchor (2026-08-03).
    assert out["verified_window"]["current_session_date"] == "2026-08-03"
