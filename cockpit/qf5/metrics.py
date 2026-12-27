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


def _finite_positive(v) -> float | None:
    """Delta: reject non-finite / non-positive prices audibly.
    Returns None for NaN, inf, <=0, or unparseable — callers count
    rejections; nothing is coerced to 0."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0:
        return None
    return f


def clean_rows(rows: list[dict], *, as_of: str) -> dict:
    """Delta validation core. Returns {closes, rejected, duplicates}:
    - PIT eligibility: session_date <= as_of AND (when present)
      published_at <= as_of; rows without published_at are
      observation-time bound (latest-vintage, labeled by callers).
    - duplicate session_dates are REFUSED (counted, last-wins never
      silent: the duplicate is rejected and reported).
    - non-finite / non-positive closes rejected and counted."""
    closes: list[tuple[str, float]] = []
    rejected = 0
    duplicates = 0
    seen: set[str] = set()
    for r in rows:
        d = str(r.get("session_date", ""))[:10]
        pub = str(r.get("published_at") or d)[:10]
        if not d or d > as_of or (pub and pub > as_of):
            rejected += 1
            continue
        c = _finite_positive(r.get("close"))
        if c is None:
            rejected += 1
            continue
        if d in seen:
            duplicates += 1
            continue
        seen.add(d)
        closes.append((d, c))
    return {"closes": sorted(closes), "rejected": rejected,
            "duplicates": duplicates}


def _valid_closes(rows: list[dict], *, as_of: str) -> list[tuple[str, float]]:
    """Backward-compatible view over clean_rows (PIT-filtered pairs)."""
    return clean_rows(rows, as_of=as_of)["closes"]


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
            if highs and lows and last[1]
            and max(v for _, v in highs) > min(v for _, v in lows)
            else None),  # Delta: zero-width range -> None, never div0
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


def log_returns_by_date(rows: list[dict], *, as_of: str,
                        holidays: set[str] | None = None) -> dict[str, float]:
    """Daily log returns keyed by END session — Delta-aligned:
    a return exists ONLY where both endpoints are consecutive
    TRADING sessions (per the NYSE calendar). A gap-spanning
    multi-session move is NOT a daily return and is excluded
    (counted separately by callers via clean_rows + calendar)."""
    closes = _valid_closes(rows, as_of=as_of)
    by_date = dict(closes)
    out: dict[str, float] = {}
    for i in range(1, len(closes)):
        d_prev, c_prev = closes[i - 1]
        d_cur, c_cur = closes[i]
        expected = sessions_between(d_prev, d_cur, holidays)
        # consecutive sessions: exactly the two endpoints, no skipped
        # trading session between them
        if len(expected) != 2:
            continue
        out[d_cur] = math.log(c_cur / c_prev)
    return out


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
