"""Independent CBOE source adapter that retains the exact raw response."""

from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from typing import Any

from cockpit.http_utils import request_json_with_backoff

CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
CBOE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": "https://www.cboe.com/",
}
OCC_SYMBOL = re.compile(r"^[A-Z]+(\d{6})([CP])(\d{8})$")


def _float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def fetch_chain(symbol: str = "SPY", timeout: int = 30) -> tuple[dict[str, Any], float, dict, dict]:
    """Return raw payload, spot, normalized book, and explicit source metadata."""
    received_at = dt.datetime.now(dt.UTC)
    raw = request_json_with_backoff(
        CBOE_URL.format(symbol=symbol.upper()),
        headers=CBOE_HEADERS,
        timeout=timeout,
        attempts=3,
        base_sleep_seconds=1.0,
    )
    data = raw.get("data") or {}
    options = data.get("options") or []
    book: dict = defaultdict(lambda: defaultdict(dict))
    latest_trade = None
    for option in options:
        match = OCC_SYMBOL.match(str(option.get("option", "")))
        if not match:
            continue
        yymmdd, call_put, strike_code = match.groups()
        expiry = dt.date(2000 + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:]))
        strike = int(strike_code) / 1000.0
        book[expiry][strike][call_put] = option
        trade_time = option.get("last_trade_time")
        if trade_time and (latest_trade is None or trade_time > latest_trade):
            latest_trade = trade_time
    spot = _float(data.get("current_price")) or _float(data.get("close")) or 0.0
    source = {
        "provider": "cboe",
        "endpoint": "delayed_quotes/options",
        "symbol": symbol.upper(),
        "received_at": received_at.isoformat(),
        "published_at": None,
        "oi_publication_note": "OI source session supplied explicitly; provider payload has no trusted OI as-of field",
        "latest_option_trade_time_raw": latest_trade,
        "option_count": len(options),
    }
    return raw, spot, book, source
