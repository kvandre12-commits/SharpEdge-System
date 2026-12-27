"""QUANT FORGE IV — authorized public financial data sources.

Each source is recorded with: license/terms, access method, cost,
rate limits, PIT/revision behavior, and what it can/cannot supply.
Only genuinely public or free-tier authorized endpoints are listed.
No unauthorized scraping. No unapproved purchases. Every fetch
records a terms snapshot at fetch time (lake catalog).

Verified live in QF-IV (this run):
  - FRED (Federal Reserve Economic Data, federalreserve.gov /
    fred.stlouisfed.org): FREE public API (api key required, free
    tier). Terms: data generally public domain (U.S. government /
    Federal Reserve); some series carry third-party restrictions
    (noted per-series). CSV download endpoint works keyless for
    small pulls (fredgraph.csv) -- recorded honestly as observed.
    PIT: ALFRED vintage dates available via API (observation +
    realtime_start/end) -- the gold standard for PIT correctness.
  - Local governed extracts (spy_truth.db): already-authorized
    holdings (yfinance/Alpaca-ingested by SharpEdge pipelines);
    treated as licensed-internal with provenance recorded.

Known but NOT used without operator approval (listed for completeness,
never fetched):
  - Alpaca market data API (free tier exists; needs account/keys)
  - Stooq (public CSV history; terms permit personal use; bulk daily)
  - CBOE delayed quotes (website terms restrict bulk collection)

Fetch discipline: User-Agent identified, rate-limited politely,
bounded size, sha256 verified against catalog expectation where the
source publishes one (FRED does not publish file hashes -- integrity
is by TLS + recorded fetch hash + revision pinning instead).
"""
from __future__ import annotations

SOURCES = {
    "fred": {
        "name": "FRED — Federal Reserve Economic Data",
        "license": "public_domain (mostly; per-series restrictions noted)",
        "access": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES> (observed working keyless) + api.stlouisfed.org with free key (ALFRED vintages)",
        "cost": "free",
        "granularity": "daily/monthly/quarterly by series",
        "pit": "ALFRED vintages (realtime_start/end) via API; CSV endpoint = latest vintage only (stated limitation)",
        "coverage": "macro/financial series from 1919+ depending on series",
        "verified_live": True,
    },
    "local_spy_truth": {
        "name": "SharpEdge spy_truth.db (yfinance/Alpaca ingested)",
        "license": "internal (operator pipelines; yfinance/Alpaca terms as ingested)",
        "access": "local SQLite extract (freeze_dataset path)",
        "cost": "already held",
        "granularity": "daily, 15m, options snapshots (OI/volume/gamma; NO quotes)",
        "pit": "observation-time only (no vintage tracking in source -- stated)",
        "coverage": "SPY daily 2024-01-31..2026-06-15; SPY 15m 2025-01-02..2026-06-15; WMT options 2026-05-27..2026-09-18",
        "verified_live": True,
    },
    "stooq": {
        "name": "Stooq daily history",
        "license": "free for personal use (per stooq.com terms)",
        "access": "https://stooq.com/q/d/l/?s=<sym>.us&i=d",
        "cost": "free",
        "granularity": "daily OHLCV",
        "pit": "latest only (no vintages)",
        "coverage": "long daily history incl. delisted (survivorship-relevant)",
        "verified_live": False,
    },
    "alpaca_data": {
        "name": "Alpaca Market Data API (free tier)",
        "license": "free tier with account; redistribution restricted",
        "access": "REST with API keys (operator credentials required)",
        "cost": "free tier / paid tiers (NOT approved -- listed only)",
        "granularity": "1m+ bars, options snapshots with quotes",
        "pit": "latest only",
        "coverage": "recent years",
        "verified_live": False,
    },
}
