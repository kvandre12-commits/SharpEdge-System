#!/usr/bin/env python3
"""Live smoke test for the Alpaca price feed. Does a REAL round-trip.

Run AFTER exporting credentials::

    export ALPACA_API_KEY=...
    export ALPACA_API_SECRET=...
    python scripts/smoke_alpaca_feed.py          # SPY, 1m/1d + 5m/5d

It fetches a handful of real bars, prints provenance + freshness, and checks the
row shape against the Yahoo contract so you KNOW the swap is honest before any
caller relies on it. No orders, no writes — read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))

import alpaca_price_source as aps  # noqa: E402

_YAHOO_REGULAR_KEYS = {
    "date", "minute_of_day", "session_minute", "open", "high", "low", "close", "volume",
}


def _report(label: str, rows: list[dict], source: dict) -> bool:
    print(f"\n=== {label} ===")
    print(f"  provider      : {source.get('provider')}")
    print(f"  timeframe     : {source.get('timeframe')}  (interval={source.get('interval')}, range={source.get('range')})")
    print(f"  feed          : {source.get('feed')}")
    print(f"  raw bars      : {source.get('raw_bar_count')}  shaped rows: {source.get('bar_count')}")
    print(f"  last bar (UTC): {source.get('last_bar_utc')}")
    print(f"  mkt price     : {source.get('regular_market_price')}")
    if not rows:
        print("  !! NO ROWS — market may be closed, or creds/feed issue.")
        return False
    sample = rows[-1]
    print(f"  last row      : {sample}")
    missing = _YAHOO_REGULAR_KEYS - set(sample.keys())
    extra = set(sample.keys()) - _YAHOO_REGULAR_KEYS
    if missing:
        print(f"  !! CONTRACT DRIFT — missing keys: {sorted(missing)}")
        return False
    if extra:
        print(f"  (note) extra keys beyond regular contract: {sorted(extra)}")
    print("  contract      : OK (matches Yahoo regular-session keys)")
    return True


def main() -> int:
    if not aps.alpaca_credentials_present():
        print("ALPACA_API_KEY / ALPACA_API_SECRET not set — export them first.")
        return 2

    ok = True
    try:
        rows, src = aps.fetch_alpaca_regular_session_chart_rows("SPY")
        ok &= _report("SPY 1m / 1d (regular session)", rows, src)
        rows5, src5 = aps.fetch_alpaca_regular_session_chart_rows(
            "SPY", interval="5m", range_="5d"
        )
        ok &= _report("SPY 5m / 5d (steward profile)", rows5, src5)
    except Exception as exc:  # noqa: BLE001 - smoke test: surface anything
        print(f"\n!! LIVE FETCH FAILED: {type(exc).__name__}: {exc}")
        return 1

    print("\n" + ("ALL GOOD " if ok else "ISSUES ABOVE "))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
