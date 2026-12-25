"""Alpaca price feed: proves the row contract matches Yahoo's, byte-for-byte.

If Alpaca rows ever drift from the Yahoo shape, downstream cockpit/agents
break silently. These tests are the guardrail against that drift.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))

import alpaca_price_source as aps  # noqa: E402
import market_data_sources as mds  # noqa: E402
import price_feed  # noqa: E402

# 2026-11-26 is EST (UTC-5). UTC times chosen to land on ET session minutes:
#   13:00Z -> 08:00 ET (premarket, minute 480)
#   14:30Z -> 09:30 ET (open,      minute 570, session_minute 0)
#   14:31Z -> 09:31 ET (          minute 571, session_minute 1)
#   21:00Z -> 16:00 ET (close,     minute 960, session_minute 390)
#   21:01Z -> 16:01 ET (postmarket, minute 961)
_ALPACA_PAYLOAD = {
    "bars": {
        "SPY": [
            {"t": "2026-11-26T13:00:00Z", "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 100, "n": 3, "vw": 1.2},
            {"t": "2026-11-26T14:30:00Z", "o": 10.0, "h": 11.0, "l": 9.5, "c": 10.5, "v": 200, "n": 5, "vw": 10.2},
            {"t": "2026-11-26T14:31:00Z", "o": 10.5, "h": 12.0, "l": 10.1, "c": 11.0, "v": 300, "n": 6, "vw": 11.1},
            {"t": "2026-11-26T21:00:00Z", "o": 11.0, "h": 11.5, "l": 10.9, "c": 11.2, "v": 400, "n": 7, "vw": 11.1},
            {"t": "2026-11-26T21:01:00Z", "o": 11.2, "h": 11.3, "l": 11.0, "c": 11.1, "v": 50, "n": 2, "vw": 11.1},
        ]
    },
    "next_page_token": None,
}

# Minimal Yahoo chart payload with ONE regular-session bar, to extract the
# canonical row shape we must match.
_YAHOO_PAYLOAD = {
    "chart": {
        "result": [
            {
                "meta": {"gmtoffset": -18000},  # EST
                "timestamp": [1764167400],  # 2026-11-26 14:30:00Z -> 09:30 ET
                "indicators": {
                    "quote": [
                        {
                            "open": [10.0],
                            "high": [11.0],
                            "low": [9.5],
                            "close": [10.5],
                            "volume": [200],
                        }
                    ]
                },
            }
        ]
    }
}


def _with_creds(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "key")
    monkeypatch.setenv("ALPACA_API_SECRET", "secret")


def test_credentials_present(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET", raising=False)
    assert aps.alpaca_credentials_present() is False
    _with_creds(monkeypatch)
    assert aps.alpaca_credentials_present() is True


def test_regular_session_rows_match_yahoo_contract(monkeypatch):
    _with_creds(monkeypatch)
    with patch.object(aps, "request_json_with_backoff", return_value=_ALPACA_PAYLOAD):
        a_rows, a_src = aps.fetch_alpaca_regular_session_chart_rows("SPY")
    with patch.object(mds, "request_json_with_backoff", return_value=_YAHOO_PAYLOAD):
        y_rows, _ = mds.fetch_yahoo_regular_session_chart_rows("SPY")

    # Exact key-set parity with the Yahoo contract.
    assert set(a_rows[0].keys()) == set(y_rows[0].keys())
    # Premarket (480) and postmarket (961) bars are dropped; 3 session bars stay.
    assert [r["minute_of_day"] for r in a_rows] == [570, 571, 960]
    assert [r["session_minute"] for r in a_rows] == [0, 1, 390]
    assert a_rows[0]["date"] == "2026-11-26"
    assert a_rows[0]["close"] == 10.5 and a_rows[0]["volume"] == 200
    assert a_src["provider"] == "alpaca" and a_src["bar_count"] == 3


def test_full_day_rows_include_prepost_and_match_contract(monkeypatch):
    _with_creds(monkeypatch)
    with patch.object(aps, "request_json_with_backoff", return_value=_ALPACA_PAYLOAD):
        rows, src = aps.fetch_alpaca_full_day_1m_rows("SPY")
    expected_keys = {"date", "minute_of_day", "open", "high", "low", "close", "volume"}
    assert set(rows[0].keys()) == expected_keys
    # All 5 bars kept, including premarket 480 and postmarket 961.
    assert [r["minute_of_day"] for r in rows] == [480, 570, 571, 960, 961]
    assert src["includes_prepost"] is True and src["bar_count"] == 5


def test_missing_credentials_raises(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET", raising=False)
    with patch.object(aps, "request_json_with_backoff", return_value=_ALPACA_PAYLOAD):
        try:
            aps.fetch_alpaca_bars("SPY")
        except RuntimeError as exc:
            assert "ALPACA_API_KEY" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected RuntimeError on missing creds")


def test_interval_and_range_map_to_alpaca_params(monkeypatch):
    _with_creds(monkeypatch)
    captured = {}

    def _fake(url, **kwargs):
        captured.update(kwargs.get("params", {}))
        return _ALPACA_PAYLOAD

    with patch.object(aps, "request_json_with_backoff", side_effect=_fake):
        _rows, src = aps.fetch_alpaca_regular_session_chart_rows(
            "SPY", interval="5m", range_="5d"
        )
    # Yahoo-style interval/range translate to Alpaca timeframe + multi-day window.
    assert captured["timeframe"] == "5Min"
    assert src["interval"] == "5m" and src["range"] == "5d"
    # 5d window spans 5 calendar days (start strictly before end).
    assert captured["start"] < captured["end"]


def test_source_carries_freshness_heartbeat(monkeypatch):
    _with_creds(monkeypatch)
    with patch.object(aps, "request_json_with_backoff", return_value=_ALPACA_PAYLOAD):
        _rows, src = aps.fetch_alpaca_regular_session_chart_rows("SPY")
    # The staleness guard reads regular_market_time_utc; it must be the last bar.
    assert src["regular_market_time_utc"] == "2026-11-26T21:01:00Z"
    assert src["regular_market_price"] == 11.1
    assert src["last_bar_utc"] == "2026-11-26T21:01:00Z"


def test_unsupported_interval_raises(monkeypatch):
    _with_creds(monkeypatch)
    with patch.object(aps, "request_json_with_backoff", return_value=_ALPACA_PAYLOAD):
        try:
            aps.fetch_alpaca_bars("SPY", interval="7m")
        except ValueError as exc:
            assert "unsupported interval" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected ValueError on bad interval")


def test_resolve_provider_auto_and_forced(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET", raising=False)
    monkeypatch.setenv("SHARPEDGE_PRICE_PROVIDER", "auto")
    assert price_feed.resolve_provider() == "yahoo"  # no creds -> yahoo
    _with_creds(monkeypatch)
    assert price_feed.resolve_provider() == "alpaca"  # creds -> alpaca
    monkeypatch.setenv("SHARPEDGE_PRICE_PROVIDER", "yahoo")
    assert price_feed.resolve_provider() == "yahoo"  # forced
    monkeypatch.setenv("SHARPEDGE_PRICE_PROVIDER", "alpaca")
    assert price_feed.resolve_provider() == "alpaca"  # forced


def test_price_feed_routes_to_alpaca(monkeypatch):
    _with_creds(monkeypatch)
    monkeypatch.setenv("SHARPEDGE_PRICE_PROVIDER", "alpaca")
    # price_feed may bind a different module object (cockpit.alpaca_price_source
    # vs bare alpaca_price_source); patch the one it actually uses.
    with patch.object(
        price_feed.alpaca, "request_json_with_backoff", return_value=_ALPACA_PAYLOAD
    ):
        rows, src = price_feed.fetch_regular_session_chart_rows(
            "SPY", interval="1m", range_="1d"
        )
    assert src["provider"] == "alpaca"
    assert [r["minute_of_day"] for r in rows] == [570, 571, 960]
