"""Real-time SPY price bars from Alpaca, shaped to the Yahoo row contract.

This is a *drop-in* replacement for the ``fetch_yahoo_*_chart_rows`` helpers in
``market_data_sources``: the row dicts it returns have identical keys/types, so
every downstream consumer (cockpit, agents, analytics) keeps working unchanged
when the price provider is switched to Alpaca.

Why a separate module: ``market_data_sources.py`` is already at the 600-line
guideline. Provider-specific fetch logic lives here, cohesively, instead of
bloating that file further.

Credentials (same env convention already used by the Alpaca ingest scripts)::

    ALPACA_API_KEY     required
    ALPACA_API_SECRET  required
    ALPACA_DATA_BASE   optional, default https://data.alpaca.markets
    ALPACA_BAR_FEED    optional, default "iex" (free). "sip" needs a paid plan.
"""

from __future__ import annotations

import datetime as dt
import os
from datetime import timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    from cockpit.http_utils import request_json_with_backoff
except ModuleNotFoundError:  # pragma: no cover - path execution fallback
    from http_utils import request_json_with_backoff

ALPACA_DATA_BASE = os.getenv("ALPACA_DATA_BASE", "https://data.alpaca.markets")
ALPACA_BARS_PATH = "/v2/stocks/bars"

# Yahoo interval string -> Alpaca timeframe. Keeps the Yahoo-shaped call sites
# (interval="5m", range_="5d", ...) working unchanged against Alpaca.
_INTERVAL_TO_TIMEFRAME = {
    "1m": "1Min",
    "2m": "2Min",
    "5m": "5Min",
    "15m": "15Min",
    "30m": "30Min",
    "60m": "1Hour",
    "1h": "1Hour",
    "1d": "1Day",
}
_RANGE_DAYS = {"1d": 1, "5d": 5, "1mo": 30, "3mo": 90}

try:
    _NY = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:  # pragma: no cover - Termux tzdata can be feral
    from dateutil import tz

    _NY = tz.gettz("America/New_York")
    if _NY is None:  # pragma: no cover
        raise

RegularSessionRow = dict[str, Any]
Source = dict[str, Any]


def alpaca_credentials_present() -> bool:
    """True when both Alpaca API env vars are set (non-empty)."""
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_API_SECRET"))


def _auth_headers() -> dict[str, str]:
    key = os.getenv("ALPACA_API_KEY", "").strip()
    secret = os.getenv("ALPACA_API_SECRET", "").strip()
    if not key or not secret:
        raise RuntimeError("Missing ALPACA_API_KEY / ALPACA_API_SECRET env vars.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _range_days(range_: str | None) -> int:
    """Number of calendar days a Yahoo-style range string spans (min 1)."""
    r = (range_ or "1d").strip().lower()
    if r.endswith("d") and r[:-1].isdigit():
        return max(1, int(r[:-1]))
    return _RANGE_DAYS.get(r, 1)


def _window(range_: str | None, now: dt.datetime | None = None) -> tuple[str, str]:
    """(start, end) ISO-Z covering the last ``range_`` NY calendar days so far."""
    now_utc = now or dt.datetime.now(dt.timezone.utc)
    now_ny = now_utc.astimezone(_NY)
    days = _range_days(range_)
    midnight_ny = now_ny.replace(hour=0, minute=0, second=0, microsecond=0)
    start_ny = midnight_ny - timedelta(days=days - 1)
    start = start_ny.astimezone(dt.timezone.utc)
    return (
        start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _to_z(ts: Any) -> str | None:
    if not ts:
        return None
    parsed = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return parsed.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_alpaca_bars(
    symbol: str = "SPY",
    *,
    interval: str = "1m",
    range_: str = "1d",
    timeout: int = 20,
    feed: str | None = None,
    now: dt.datetime | None = None,
) -> tuple[list[dict[str, Any]], Source]:
    """Raw Alpaca bars at ``interval`` over ``range_`` (incl. pre/post market).

    Returns ``(bars, source)`` where each bar is Alpaca's native dict
    (keys ``t,o,h,l,c,v,n,vw``) and ``source`` carries provenance plus the
    ``regular_market_time_utc`` / ``regular_market_price`` freshness heartbeat
    that staleness guards depend on (parity with the Yahoo source dict).
    """
    timeframe = _INTERVAL_TO_TIMEFRAME.get(interval.lower())
    if timeframe is None:
        raise ValueError(f"unsupported interval {interval!r} for Alpaca bars")
    feed = feed or os.getenv("ALPACA_BAR_FEED", "iex")
    adjustment = os.getenv("ALPACA_BAR_ADJUSTMENT", "raw")
    start_iso, end_iso = _window(range_, now)
    url = f"{ALPACA_DATA_BASE}{ALPACA_BARS_PATH}"
    headers = _auth_headers()
    params: dict[str, Any] = {
        "symbols": symbol,
        "timeframe": timeframe,
        "limit": int(os.getenv("ALPACA_BAR_LIMIT", "10000")),
        "adjustment": adjustment,
        "feed": feed,
        "sort": "asc",
        "start": start_iso,
        "end": end_iso,
    }

    bars: list[dict[str, Any]] = []
    pages = 0
    page_token: str | None = None
    while True:
        page_params = dict(params)
        if page_token:
            page_params["page_token"] = page_token
        payload = request_json_with_backoff(
            url, params=page_params, headers=headers, timeout=timeout, attempts=4
        )
        pages += 1
        bars.extend((payload.get("bars") or {}).get(symbol) or [])
        next_token = payload.get("next_page_token")
        if next_token is not None and not isinstance(next_token, str):
            raise ValueError(
                f"Alpaca pagination token must be str|None, got {type(next_token).__name__}"
            )
        page_token = next_token
        if not page_token:
            break

    last_bar = bars[-1] if bars else None
    source: Source = {
        "provider": "alpaca",
        "endpoint": url,
        "symbol": symbol,
        "timeframe": timeframe,
        "interval": interval,
        "range": range_,
        "feed": feed,
        "adjustment": adjustment,
        "requested_start": start_iso,
        "requested_end": end_iso,
        "pages_fetched": pages,
        "raw_bar_count": len(bars),
        # Freshness heartbeat consumed by staleness guards (Yahoo-dict parity).
        "last_bar_utc": _to_z(last_bar["t"]) if last_bar else None,
        "regular_market_time_utc": _to_z(last_bar["t"]) if last_bar else None,
        "regular_market_price": float(last_bar["c"]) if last_bar else None,
    }
    return bars, source


def _ny_minute(bar_ts: str) -> tuple[str, int]:
    """(NY date iso, minute_of_day) for an Alpaca UTC bar timestamp."""
    ts = dt.datetime.fromisoformat(str(bar_ts).replace("Z", "+00:00"))
    local = ts.astimezone(_NY)
    return local.date().isoformat(), local.hour * 60 + local.minute


def _shaped(bar: dict[str, Any], minute: int, *, session: bool) -> RegularSessionRow:
    close = float(bar["c"])
    row: RegularSessionRow = {
        "minute_of_day": minute,
        "open": float(bar.get("o", close)),
        "high": float(bar.get("h", close)),
        "low": float(bar.get("l", close)),
        "close": close,
        "volume": int(bar.get("v") or 0),
    }
    if session:
        row["session_minute"] = minute - 570
    return row


def fetch_alpaca_regular_session_chart_rows(
    symbol: str = "SPY",
    *,
    interval: str = "1m",
    range_: str = "1d",
    timeout: int = 20,
    now: dt.datetime | None = None,
) -> tuple[list[RegularSessionRow], Source]:
    """Regular-session (09:30-16:00 ET) rows matching the Yahoo contract."""
    bars, source = fetch_alpaca_bars(
        symbol, interval=interval, range_=range_, timeout=timeout, now=now
    )
    rows: list[RegularSessionRow] = []
    for bar in bars:
        if bar.get("c") is None:
            continue
        date_iso, minute = _ny_minute(bar["t"])
        if 570 <= minute <= 960:  # 09:30-16:00 ET
            row = _shaped(bar, minute, session=True)
            row = {"date": date_iso, **row}
            rows.append(row)
    session_date = rows[-1]["date"] if rows else None
    return rows, {**source, "bar_count": len(rows), "session_date": session_date}


def fetch_alpaca_full_day_1m_rows(
    symbol: str = "SPY",
    *,
    timeout: int = 20,
    now: dt.datetime | None = None,
) -> tuple[list[RegularSessionRow], Source]:
    """Full-day 1m rows INCLUDING pre/post market, matching the Yahoo contract."""
    bars, source = fetch_alpaca_bars(symbol, interval="1m", range_="1d", timeout=timeout, now=now)
    rows: list[RegularSessionRow] = []
    for bar in bars:
        if bar.get("c") is None:
            continue
        date_iso, minute = _ny_minute(bar["t"])
        row = _shaped(bar, minute, session=False)
        row = {"date": date_iso, **row}
        rows.append(row)
    session_date = rows[-1]["date"] if rows else None
    return rows, {
        **source,
        "bar_count": len(rows),
        "includes_prepost": True,
        "session_date": session_date,
    }
