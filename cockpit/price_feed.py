"""Provider-agnostic price-feed selector for SharpEdge intraday rows.

One job: hand callers the best available 1-minute SPY rows WITHOUT changing the
row contract. Downstream code never learns which provider answered.

Selection is controlled by ``SHARPEDGE_PRICE_PROVIDER``:

    "auto"   (default) -> Alpaca when credentials are present, else Yahoo
    "alpaca"           -> force Alpaca (raises if creds missing)
    "yahoo"            -> force Yahoo (the historical free/delayed behavior)

Because the default is ``auto`` and Alpaca needs credentials, a repo with no
Alpaca keys keeps its exact current Yahoo behavior. Drop the keys in and it
upgrades to real-time with zero code changes.
"""

from __future__ import annotations

import os
from typing import Any

try:
    from cockpit import alpaca_price_source as alpaca
    from cockpit import market_data_sources as yahoo
except ModuleNotFoundError:  # pragma: no cover - path execution fallback
    import alpaca_price_source as alpaca
    import market_data_sources as yahoo

Rows = list[dict[str, Any]]
Source = dict[str, Any]


def resolve_provider() -> str:
    """Return the concrete provider name ("alpaca" or "yahoo") to use now."""
    choice = os.getenv("SHARPEDGE_PRICE_PROVIDER", "auto").strip().lower()
    if choice == "alpaca":
        return "alpaca"
    if choice == "yahoo":
        return "yahoo"
    # auto
    return "alpaca" if alpaca.alpaca_credentials_present() else "yahoo"


def fetch_regular_session_chart_rows(
    symbol: str = "SPY", **kwargs: Any
) -> tuple[Rows, Source]:
    """Regular-session 1m rows from the selected provider (Yahoo contract)."""
    if resolve_provider() == "alpaca":
        return alpaca.fetch_alpaca_regular_session_chart_rows(symbol, **kwargs)
    return yahoo.fetch_yahoo_regular_session_chart_rows(symbol, **kwargs)


def fetch_full_day_1m_rows(
    symbol: str = "SPY", **kwargs: Any
) -> tuple[Rows, Source]:
    """Full-day (incl. pre/post) 1m rows from the selected provider."""
    if resolve_provider() == "alpaca":
        return alpaca.fetch_alpaca_full_day_1m_rows(symbol, **kwargs)
    return yahoo.fetch_yahoo_full_day_1m_rows(symbol, **kwargs)
