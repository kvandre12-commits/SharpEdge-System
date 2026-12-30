"""Historical-layer wiring in make_cockpit._historical_daily_shared.

Invariants:
- warm DB: zero live fetches, finalized rows only, provisional tail absent
  (never silently labeled final),
- cold DB: exactly one live fetch, finalized subset upserted, provisional
  tail appended from that same fetch and labeled in source provenance,
- live failure on cold DB propagates (consumer fail-soft engages).
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cockpit"))

import historical_layer as hl  # noqa: E402
import make_cockpit  # noqa: E402

TODAY = dt.date(2026, 12, 29)


def _bars(dates):
    return [
        {"date": d, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10}
        for d in dates
    ]


def test_warm_db_zero_live_fetches(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    hl.upsert_finalized_bars("SPY", _bars(["2026-12-24", "2026-12-28"]), db_path=db, end_date=TODAY)
    with (
        patch.object(make_cockpit, "fetch_yahoo_daily_bars") as live,
        patch.object(hl, "market_today", return_value=TODAY),
    ):
        rows, source = make_cockpit._historical_daily_shared("SPY", db_path=db)
    live.assert_not_called()
    assert [r["date"] for r in rows] == ["2026-12-24", "2026-12-28"]
    assert source["historical_layer"] == "db_finalized"
    assert source["provisional_last_date"] is None
    assert source["content_hash"]


def test_cold_db_one_fetch_backfills_and_appends_provisional(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    live_rows = _bars(["2026-12-24", "2026-12-28", "2026-12-29"])
    with (
        patch.object(make_cockpit, "fetch_yahoo_daily_bars",
                     return_value=(live_rows, {"provider": "yahoo"})) as live,
        patch.object(hl, "market_today", return_value=TODAY),
    ):
        rows, source = make_cockpit._historical_daily_shared("%5EVIX", db_path=db)
    live.assert_called_once_with("%5EVIX")
    assert [r["date"] for r in rows] == ["2026-12-24", "2026-12-28", "2026-12-29"]
    assert source["historical_layer"] == "live_fetch_backfill"
    assert source["provisional_last_date"] == "2026-12-29"
    stored, _ = hl.finalized_daily_bars("%5EVIX", db_path=db, end_date=TODAY)
    assert [r["date"] for r in stored] == ["2026-12-24", "2026-12-28"]


def test_cold_db_live_failure_propagates(tmp_path: Path) -> None:
    with (
        patch.object(hl, "market_today", return_value=TODAY),
        patch.object(make_cockpit, "fetch_yahoo_daily_bars",
                     side_effect=RuntimeError("yahoo down")),
    ):
        try:
            make_cockpit._historical_daily_shared("SPY", db_path=tmp_path / "missing.db")
            raise AssertionError("must propagate so fail-soft engages")
        except RuntimeError as exc:
            assert "yahoo down" in str(exc)


def test_copy_isolation_through_shared_historical(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    hl.upsert_finalized_bars("SPY", _bars(["2026-12-28"]), db_path=db, end_date=TODAY)
    with patch.object(hl, "market_today", return_value=TODAY):
        rows_a, _ = make_cockpit._historical_daily_shared("SPY", db_path=db)
        rows_b, _ = make_cockpit._historical_daily_shared("SPY", db_path=db)
    rows_a[0]["close"] = -1.0
    assert rows_b[0]["close"] == 1.5
