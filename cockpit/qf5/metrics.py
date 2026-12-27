"""QF5 PIT metrics — pure functions over governed bar series.

Every metric is computed point-in-time: only rows with
session_date <= as_of are used (via the lake's as_of_rows). Missing
sessions stay missing; no zero-fill, no forward-fill, ever.

Realized volatility and implied volatility are different kinds and
are never substituted for one another (mission req. 4).
"""
from __future__ import annotations

import math
import statistics
from datetime import date, timedelta

from .trading_calendar import sessions_between

TRADING_DAYS_YEAR = 252


def _valid_closes(rows: list[dict], *, as_of: str) -> list[tuple[str, float]]:
    """(session_date, close) pairs, PIT-filtered, gaps preserved."""
    out: list[tuple[str, float]] = []
    for r in rows:
        d = str(r.get("session_date", ""))[:10]
        c = r.get("close")
        if not d or d > as_of or c is None:
            continue
        try:
            out.append((d, float(c)))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def rolling_range_52w(rows: list[dict], *, as_of: str,
                      lookback_days: int = 365) -> dict:
    """52-week high/low from actual traded sessions in the lookback
    window (calendar days), PIT as of `as_of`."""
    start = (date.fromisoformat(as_of) - timedelta(days=lookback_days)).isoformat()
    window = [(d, c) for d, c in _valid_closes(rows, as_of=as_of) if d >= start]
    def _in_window(r: dict) -> bool:
        d = str(r.get("session_date", ""))[:10]
        return start <= d <= as_of

    highs = [(str(r["session_date"])[:10], float(r["high"])) for r in rows
             if _in_window(r) and r.get("high") is not None]
    lows = [(str(r["session_date"])[:10], float(r["low"])) for r in rows
            if _in_window(r) and r.get("low") is not None]
    closes = _valid_closes(rows, as_of=as_of)
    last = closes[-1] if closes else (None, None)
    return {
        "as_of": as_of, "window_start": start,
        "sessions": len(window),
        "low": min(v for _, v in lows) if lows else None,
        "low_date": min(lows, key=lambda t: t[1])[0] if lows else None,
        "high": max(v for _, v in highs) if highs else None,
        "high_date": max(highs, key=lambda t: t[1])[0] if highs else None,
        "last_close": last[1], "last_session": last[0],
        "cushion_over_low_pct": (
            (last[1] / min(v for _, v in lows) - 1) * 100
            if lows and last[1] else None),
        "pct_of_range": (
            (last[1] - min(v for _, v in lows))
            / (max(v for _, v in highs) - min(v for _, v in lows))
            if highs and lows and last[1] else None),
    }


def realized_vol(rows: list[dict], *, as_of: str, window: int = 30,
                 annualize: bool = True) -> dict:
    """Realized vol from log returns over the last `window` sessions.
    Kind: REALIZED — never recorded as implied vol."""
    closes = _valid_closes(rows, as_of=as_of)
    rets = [math.log(closes[i][1] / closes[i - 1][1])
            for i in range(1, len(closes))
            if closes[i - 1][1] > 0 and closes[i][1] > 0]
    used = rets[-window:] if window else rets
    n = len(used)
    if n < 5:
        return {"kind": "realized_volatility", "window": window, "n": n,
                "rv": None, "note": "insufficient returns (need >=5)"}
    sd = statistics.stdev(used)
    rv = sd * math.sqrt(TRADING_DAYS_YEAR) if annualize else sd
    return {"kind": "realized_volatility", "window": window, "n": n,
            "rv": rv, "daily_sd": sd,
            "last_session": closes[-1][0] if closes else None}


def log_returns_by_date(rows: list[dict], *, as_of: str) -> dict[str, float]:
    closes = _valid_closes(rows, as_of=as_of)
    return {closes[i][0]: math.log(closes[i][1] / closes[i - 1][1])
            for i in range(1, len(closes))
            if closes[i - 1][1] > 0 and closes[i][1] > 0}


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 10 or len(ys) != n:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs)
                    * sum((y - my) ** 2 for y in ys))
    return (num / den) if den > 0 else None


def correlation(rows_a: list[dict], rows_b: list[dict], *, as_of: str,
                window: int = 126) -> dict:
    """Pearson correlation of daily log returns on COMMON sessions only.
    Era-disjoint series yield n=0 -> correlation None (missing, not 0)."""
    ra = log_returns_by_date(rows_a, as_of=as_of)
    rb = log_returns_by_date(rows_b, as_of=as_of)
    common = sorted(set(ra) & set(rb))
    if window:
        common = common[-window:]
    corr = (pearson([ra[d] for d in common], [rb[d] for d in common])
            if len(common) >= 10 else None)
    return {"kind": "correlation", "n_common": len(common),
            "correlation": corr,
            "window_sessions": common[0] if common else None,
            "window_end": common[-1] if common else None,
            "note": None if corr is not None else
                    "insufficient common sessions (missing, not zero)"}


def pair_ratio(price_a: float | None, price_b: float | None) -> float | None:
    if price_a is None or price_b is None:
        return None  # missing propagates as missing
    if price_b == 0:
        return None  # zero denominator is not a ratio
    return price_a / price_b


def cushion_pct(price: float | None, level: float | None) -> float | None:
    """Distance above a hard level, in %. None if either side missing."""
    if price is None or level in (None, 0):
        return None
    return (price / level - 1) * 100


def breakeven_check(spot: float | None, breakeven: float | None) -> dict:
    """Options-engine breakeven vs current spot (direction-aware)."""
    if spot is None or breakeven is None:
        return {"spot": spot, "breakeven": breakeven, "state": "unknown",
                "pct_spot_vs_breakeven": None,
                "note": "missing input — state withheld (UNKNOWN)"}
    pct = (spot / breakeven - 1) * 100
    return {"spot": spot, "breakeven": breakeven,
            "pct_spot_vs_breakeven": pct,
            "note": "sign interpretation depends on long/short structure"}
