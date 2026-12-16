"""Vendor fetch layer for the divergence scanner (EDGAR + yfinance, fail-soft).

Quarterly fundamentals prefer SEC EDGAR (filed-date PIT availability,
full history); yfinance is the fallback and its ~5-quarter window means
YoY-less quarters there are labeled honestly via `source`.

Each fetcher returns normalized records or empty/None on failure. A name
with a failed fundamental fetch is *unclassified*, never silently healthy.
Results cache to JSON under data/divergence_cache/ so backtests are
reproducible and we don't hammer the vendor on every rerun.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

from .fundamentals import (
    AnalystAction,
    EarningsPrint,
    InsiderFlow,
    QuarterlyFundamentals,
    parse_insider_transactions,
    quarterly_trajectory,
)


import math

CACHE_DIR = Path(os.getenv("DIVERGENCE_CACHE_DIR", "data/divergence_cache"))


def _clean_bars(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop invalid rows (NaN/inf/non-positive prices -- e.g. Yahoo's
    in-progress today row with close=NaN). A scanner that ingests NaN
    closes classifies every name 'unclassified' and lies by omission."""
    out: list[dict[str, Any]] = []
    for b in bars:
        try:
            o, h, l, c = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
        except Exception:
            continue
        if not all(math.isfinite(x) and x > 0 for x in (o, h, l, c)):
            continue
        if h < l or c > h * 1.05 or c < l * 0.95:
            continue  # inconsistent OHLC (bad tick / split artifact)
        out.append({**b, "open": o, "high": h, "low": l, "close": c,
                    "volume": float(b.get("volume") or 0.0)})
    out.sort(key=lambda b: b["date"])
    # Dedupe by date, keep last.
    seen: dict[str, dict[str, Any]] = {}
    for b in out:
        seen[str(b["date"])] = b
    return [seen[k] for k in sorted(seen)]


def _cache_path(symbol: str, kind: str) -> Path:
    return CACHE_DIR / f"{symbol.upper()}_{kind}.json"


def _read_cache(symbol: str, kind: str) -> Any | None:
    p = _cache_path(symbol, kind)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _sanitize(obj: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None (json.dumps would otherwise emit
    bare NaN tokens that poison every downstream comparison)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _write_cache(symbol: str, kind: str, payload: Any) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(symbol, kind).write_text(json.dumps(_sanitize(payload), allow_nan=False))
    except Exception:
        pass


def fetch_daily_bars(
    symbol: str, period: str = "3y", use_cache: bool = True
) -> list[dict[str, Any]]:
    """Daily OHLCV bars via the house Yahoo path, cached as JSON."""
    if use_cache:
        cached = _read_cache(symbol, "daily")
        if cached:
            cleaned = _clean_bars(cached)
            if len(cleaned) != len(cached):
                _write_cache(symbol, "daily", cleaned)  # heal cache in place
            return cleaned
    bars: list[dict[str, Any]] = []
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from cockpit.market_data_sources import fetch_yahoo_daily_bars

        raw = fetch_yahoo_daily_bars(symbol, period=period)
        for row in raw or []:
            bars.append(
                {
                    "date": str(row["date"])[:10],
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row.get("volume") or 0.0),
                }
            )
    except Exception:
        bars = []
    if not bars:
        # Fallback: yfinance history (same vendor, different endpoint shape).
        try:
            import yfinance as yf

            hist = yf.Ticker(symbol).history(period=period, auto_adjust=False)
            for ts, r in hist.iterrows():
                bars.append(
                    {
                        "date": ts.date().isoformat(),
                        "open": float(r["Open"]),
                        "high": float(r["High"]),
                        "low": float(r["Low"]),
                        "close": float(r["Close"]),
                        "volume": float(r.get("Volume") or 0.0),
                    }
                )
        except Exception:
            bars = []
    bars = _clean_bars(bars)
    if bars:
        _write_cache(symbol, "daily", bars)
    return bars


def fetch_quarterly(symbol: str, use_cache: bool = True) -> list[QuarterlyFundamentals]:
    if use_cache:
        cached = _read_cache(symbol, "quarterly")
        if cached:
            # Trust cache only if it is EDGAR-sourced or has YoY history;
            # legacy yfinance caches (5 quarters, NaN revenue) refetch.
            srcs = {r.get("source", "") for r in cached if isinstance(r, dict)}
            has_yoy = any(isinstance(r, dict) and r.get("revenue_yoy") is not None for r in cached)
            if "sec_edgar_filed_date" in srcs or has_yoy:
                fixed = []
                for r in cached:
                    if not isinstance(r, dict):
                        continue
                    # Heal legacy NaN cells instead of trusting them.
                    fixed.append({k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                                  for k, v in r.items()})
                return [_quarterly_from_dict(symbol, r) for r in fixed]
    # Preferred source: SEC EDGAR (filed-date PIT, full history).
    try:
        from .edgar import fetch_edgar_quarterly

        edgar_out = fetch_edgar_quarterly(symbol)
        if len(edgar_out) >= 8:
            _write_cache(symbol, "quarterly", [q.to_dict() for q in edgar_out])
            return edgar_out
    except Exception:
        pass
    out: list[QuarterlyFundamentals] = []
    try:
        import yfinance as yf

        inc = yf.Ticker(symbol).get_income_stmt(freq="quarterly")
        if inc is not None and len(inc):
            rows = []
            for col in inc.columns:
                row = {"period_end": str(col)[:10]}
                for key in inc.index:
                    try:
                        v = inc.loc[key, col]
                        row[str(key)] = None if v is None else float(v)
                    except Exception:
                        row[str(key)] = None
                rows.append(row)
            out = quarterly_trajectory(symbol, rows)
    except Exception:
        out = []
    _write_cache(symbol, "quarterly", [q.to_dict() for q in out])
    return out


def _quarterly_from_dict(symbol: str, r: dict[str, Any]) -> QuarterlyFundamentals:
    fields = {f: r.get(f) for f in QuarterlyFundamentals.__dataclass_fields__}
    fields.setdefault("symbol", symbol)
    return QuarterlyFundamentals(**fields)


def fetch_earnings_prints(symbol: str, use_cache: bool = True) -> list[EarningsPrint]:
    if use_cache:
        cached = _read_cache(symbol, "earnings")
        if cached is not None:
            return [EarningsPrint(**r) for r in cached]
    out: list[EarningsPrint] = []
    try:
        import yfinance as yf

        ed = yf.Ticker(symbol).get_earnings_dates(limit=24)
        if ed is not None and len(ed):
            for ts, r in ed.iterrows():
                def f(v: Any) -> float | None:
                    try:
                        return float(v)
                    except Exception:
                        return None

                out.append(
                    EarningsPrint(
                        symbol=symbol,
                        earnings_date=ts.date().isoformat() if hasattr(ts, "date") else str(ts)[:10],
                        reported_eps=f(r.get("Reported EPS")),
                        eps_estimate=f(r.get("EPS Estimate")),
                        surprise_pct=f(r.get("Surprise(%)")),
                    )
                )
    except Exception:
        out = []
    out.sort(key=lambda p: p.earnings_date)
    _write_cache(symbol, "earnings", [p.to_dict() for p in out])
    return out


def fetch_analyst_actions(symbol: str, use_cache: bool = True) -> list[AnalystAction]:
    if use_cache:
        cached = _read_cache(symbol, "analyst")
        if cached is not None:
            return [AnalystAction(**r) for r in cached]
    out: list[AnalystAction] = []
    try:
        import yfinance as yf

        up = yf.Ticker(symbol).get_upgrades_downgrades()
        if up is not None and len(up):
            for ts, r in up.iterrows():
                def f(v: Any) -> float | None:
                    try:
                        x = float(v)
                        return x if x > 0 else None
                    except Exception:
                        return None

                when = ts.date().isoformat() if hasattr(ts, "date") else str(ts)[:10]
                out.append(
                    AnalystAction(
                        symbol=symbol,
                        action_date=when,
                        firm=str(r.get("Firm", "")),
                        action=str(r.get("Action", "")).lower(),
                        to_grade=str(r.get("ToGrade", "")),
                        from_grade=str(r.get("FromGrade", "")),
                        price_target_action=str(r.get("priceTargetAction", "")),
                        current_pt=f(r.get("currentPriceTarget")),
                        prior_pt=f(r.get("priorPriceTarget")),
                    )
                )
    except Exception:
        out = []
    out.sort(key=lambda a: a.action_date)
    _write_cache(symbol, "analyst", [a.to_dict() for a in out])
    return out


def fetch_insider_flows(symbol: str, use_cache: bool = True) -> list[InsiderFlow]:
    if use_cache:
        cached = _read_cache(symbol, "insider")
        if cached is not None:
            return [InsiderFlow(**r) for r in cached]
    out: list[InsiderFlow] = []
    try:
        import yfinance as yf

        it = yf.Ticker(symbol).get_insider_transactions()
        if it is not None and len(it):
            rows = [
                {
                    "Start Date": str(r.get("Start Date", ""))[:10],
                    "Text": str(r.get("Text", "")),
                    "Insider": str(r.get("Insider", "")),
                    "Position": str(r.get("Position", "")),
                    "Shares": r.get("Shares"),
                    "Value": r.get("Value"),
                }
                for _, r in it.iterrows()
            ]
            out = parse_insider_transactions(symbol, rows)
    except Exception:
        out = []
    _write_cache(symbol, "insider", [f.to_dict() for f in out])
    return out


def fetch_sector(symbol: str) -> str | None:
    """Best-effort GICS-ish sector string for peer grouping. None on failure."""
    try:
        import yfinance as yf

        info = yf.Ticker(symbol).get_info()
        return info.get("sector") or info.get("industry") or None
    except Exception:
        return None


def all_fundamentals_for_date(
    symbol: str, as_of: date, use_cache: bool = True
) -> tuple[list[QuarterlyFundamentals], list[EarningsPrint], list[AnalystAction], list[InsiderFlow]]:
    """Load (cache or fetch) all PIT fundamental series for one symbol."""
    return (
        fetch_quarterly(symbol, use_cache),
        fetch_earnings_prints(symbol, use_cache),
        fetch_analyst_actions(symbol, use_cache),
        fetch_insider_flows(symbol, use_cache),
    )
