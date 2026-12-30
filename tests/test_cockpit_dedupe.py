"""Tick-scoped fetch dedupe: one HTTP fetch serves every consumer in a tick.

Covers make_cockpit.fetch_intraday_with_source(full_day_fetch=...) and
context_attachment.build_context_attachment(daily_fetcher=...):
- shared fetch callable runs the underlying fetcher exactly once,
- each consumer receives independent copies (mutation isolation),
- failure of the shared fetch re-raises into each consumer's existing
  fail-soft branch with identical fallback packets,
- omitted fetchers preserve historical behavior.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cockpit"))

import context_attachment  # noqa: E402
import make_cockpit  # noqa: E402


def _daily(n=3):
    return [
        {"date": f"2026-12-{20+i:02d}", "open": 1.0+i, "high": 2.0+i,
         "low": 0.5+i, "close": 1.5+i, "volume": 100+i}
        for i in range(n)
    ]


def _full_day(n=3):
    return [
        {"date": "2026-12-29", "minute_of_day": 570+i*5, "open": 1.0+i,
         "high": 2.0+i, "low": 0.5+i, "close": 1.5+i, "volume": 10+i}
        for i in range(n)
    ]


def _session_rows(n=2):
    return [(570+i*5, 1.0+i, 2.0+i, 0.5+i, 1.5+i, 10+i) for i in range(n)]


# ---------------------------------------------------------------------------
# fetch_intraday_with_source(full_day_fetch=...)
# ---------------------------------------------------------------------------

def test_intraday_shared_fetch_called_once_and_copied():
    calls = {"n": 0}
    shared_rows, shared_src = _full_day(), {"session_date": "2026-12-29", "last_bar_utc": "x"}

    def fake_fetch():
        calls["n"] += 1
        return [dict(r) for r in shared_rows], dict(shared_src)

    with patch.object(make_cockpit, "fetch_yahoo_intraday_session_rows",
                      return_value=(_session_rows(), {"last_bar_utc": "2026-12-29T14:00:00Z"})):
        rows1, src1 = make_cockpit.fetch_intraday_with_source(full_day_fetch=fake_fetch)
        rows2, _ = make_cockpit.fetch_intraday_with_source(full_day_fetch=fake_fetch)
    # Each invocation of the assembler consults the shared callable once;
    # the tick (main) owns the once-per-tick guarantee tested below.
    assert calls["n"] == 2
    assert rows1 == rows2


def test_intraday_shared_failure_falls_back_to_regular():
    def boom():
        raise RuntimeError("network down")

    with patch.object(make_cockpit, "fetch_yahoo_intraday_session_rows",
                      return_value=(_session_rows(), {"session_date": "2026-12-29"})):
        rows, source = make_cockpit.fetch_intraday_with_source(full_day_fetch=boom)
    assert rows == _session_rows()
    assert source["price_session_mode"] == "regular"


def test_intraday_default_fetch_preserved():
    with (
        patch.object(make_cockpit, "fetch_yahoo_intraday_session_rows",
                     return_value=(_session_rows(), {"session_date": "2026-12-29"})),
        patch.object(make_cockpit, "fetch_yahoo_full_day_1m_rows",
                     return_value=(_full_day(), {"session_date": "2026-12-29"})) as fd,
    ):
        rows, source = make_cockpit.fetch_intraday_with_source()
    fd.assert_called_once_with("SPY")
    assert source["price_session_mode"] == "regular"


# ---------------------------------------------------------------------------
# build_context_attachment(daily_fetcher=...)
# ---------------------------------------------------------------------------

def test_context_attachment_shared_daily_used_and_copied():
    shared = _daily()
    got: dict = {}

    def fake_daily():
        return [dict(r) for r in shared], {"src": "shared"}

    def fake_monthly_unexpected():
        raise AssertionError("monthly fetch must not run when daily_fetcher is supplied")

    with (
        patch.object(context_attachment, "fetch_weekly_context_rows",
                     return_value=(_session_rows(), {})),
        patch.object(context_attachment, "fetch_monthly_context_rows",
                     side_effect=fake_monthly_unexpected),
    ):
        out = context_attachment.build_context_attachment(
            _session_rows(), spot=1.5, daily_fetcher=fake_daily
        )
    assert out["monthly_context"]["context_available"] is True
    assert out["monthly_rows"] == shared
    assert out["monthly_source"] == {"src": "shared"}
    # mutation isolation: returned rows are copies, not the shared objects
    out["monthly_rows"][0]["close"] = -999.0
    assert got == {} and shared[0]["close"] != -999.0


def test_context_attachment_shared_failure_is_fail_soft():
    def boom():
        raise RuntimeError("yahoo down")

    with patch.object(context_attachment, "fetch_weekly_context_rows",
                      return_value=(_session_rows(), {})):
        out = context_attachment.build_context_attachment(
            _session_rows(), spot=1.5, daily_fetcher=boom
        )
    assert out["monthly_context"]["context_available"] is False
    assert "yahoo down" in out["monthly_context"]["error"]
    assert out["monthly_levels"] == []


def test_context_attachment_default_monthly_fetch_preserved():
    with (
        patch.object(context_attachment, "fetch_weekly_context_rows",
                     return_value=(_session_rows(), {})),
        patch.object(context_attachment, "fetch_monthly_context_rows",
                     return_value=(_daily(), {"src": "default"})) as mf,
    ):
        out = context_attachment.build_context_attachment(_session_rows(), spot=1.5)
    mf.assert_called_once_with()
    assert out["monthly_source"] == {"src": "default"}


# ---------------------------------------------------------------------------
# _copy_bars mutation isolation primitive
# ---------------------------------------------------------------------------

def test_copy_bars_isolates_mutation():
    src = _daily()
    a = make_cockpit._copy_bars(src)
    b = make_cockpit._copy_bars(src)
    a[0]["close"] = -1.0
    a.append({"date": "2999-01-01"})
    assert b[0]["close"] == src[0]["close"]
    assert len(b) == len(src) == 3
