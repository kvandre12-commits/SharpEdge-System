"""Deterministic reference-map derivation for SharpEdge trade cards.

Why this exists: ``monitor_trade_card_activation.py`` had the prior-day levels
(PDH/PDL/PDC) and the overnight downside rail baked into CLI defaults for one
specific day (2026-12-04). Running it on any other day re-judged the live tape
against stale frozen numbers. These pure functions derive the whole reference
map from real data so a correct card can be generated every day.

Everything here is network-free and side-effect-free so it can be unit tested
offline. The orchestrator (``build_fresh_trade_card.py``) fetches the data and
feeds it in.

Bar conventions (match cockpit.market_data_sources):
* daily bar dict: ``{"date": "YYYY-MM-DD", "high": .., "low": .., "close": ..}``
* intraday row dict: ``{"minute_of_day": int, "high": .., "low": .., ...}``
  where ``minute_of_day`` is exchange-local (09:30 ET == 570, 04:00 == 240).
"""

from __future__ import annotations

from typing import Any

# Exchange-local minute-of-day boundaries.
PREMARKET_START_MIN = 240  # 04:00 ET (Yahoo premarket starts here)
REGULAR_OPEN_MIN = 570     # 09:30 ET
# Early "overnight balance" window ends before the typical 08:30 ET catalyst,
# so the balance high is the pre-drive acceptance high, not the open-drive push.
DEFAULT_BALANCE_CUTOFF_MIN = 480  # 08:00 ET


def parse_daily_bars(chart_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse a Yahoo ``interval=1d`` chart result into daily OHLC dicts.

    Bars with a null close (e.g. today's not-yet-formed bar on some feeds) are
    dropped. The returned list is in chronological order.
    """
    import datetime as dt

    meta = chart_result.get("meta", {})
    gmt = int(meta.get("gmtoffset") or 0)
    ts = chart_result.get("timestamp") or []
    quote = (chart_result.get("indicators", {}).get("quote") or [{}])[0]
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    bars: list[dict[str, Any]] = []
    for idx, epoch in enumerate(ts):
        close = closes[idx] if idx < len(closes) else None
        high = highs[idx] if idx < len(highs) else None
        low = lows[idx] if idx < len(lows) else None
        if close is None or high is None or low is None:
            continue
        local = dt.datetime.fromtimestamp(epoch + gmt, dt.timezone.utc)
        bars.append(
            {
                "date": local.date().isoformat(),
                "high": float(high),
                "low": float(low),
                "close": float(close),
            }
        )
    return bars


def prior_session_levels(
    daily_bars: list[dict[str, Any]], today_iso: str
) -> dict[str, Any] | None:
    """PDH/PDL/PDC from the last COMPLETED regular session before ``today``.

    This is the off-by-one fix: Yahoo's daily range includes today's still
    in-progress bar (dated today). We select the most recent bar whose date is
    strictly BEFORE today, so we never read today's partial candle as the
    "prior day".
    """
    prior = [bar for bar in daily_bars if bar["date"] < today_iso]
    if not prior:
        return None
    last = prior[-1]
    return {
        "PDH": last["high"],
        "PDL": last["low"],
        "PDC": last["close"],
        "prior_session_date": last["date"],
    }


def _premarket_rows(
    intraday_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        row
        for row in intraday_rows
        if PREMARKET_START_MIN <= row["minute_of_day"] < REGULAR_OPEN_MIN
    ]


def premarket_levels(
    intraday_rows: list[dict[str, Any]],
    *,
    balance_cutoff_min: int = DEFAULT_BALANCE_CUTOFF_MIN,
) -> dict[str, Any]:
    """Premarket high/low and the overnight (early-balance) high.

    ``overnight_balance_high`` is the high of the pre-catalyst balance window
    [04:00, cutoff) ET — the chosen methodology for the bear-branch downside
    intermediate rail (Dec 4's 732.50 was this value).
    """
    pm = _premarket_rows(intraday_rows)
    if not pm:
        return {
            "premarket_high": None,
            "premarket_low": None,
            "overnight_balance_high": None,
        }
    early = [row for row in pm if row["minute_of_day"] < balance_cutoff_min]
    return {
        "premarket_high": max(row["high"] for row in pm),
        "premarket_low": min(row["low"] for row in pm),
        "overnight_balance_high": (
            max(row["high"] for row in early) if early else None
        ),
    }


def build_reference_map(
    daily_bars: list[dict[str, Any]],
    intraday_rows: list[dict[str, Any]],
    today_iso: str,
    *,
    balance_cutoff_min: int = DEFAULT_BALANCE_CUTOFF_MIN,
) -> dict[str, Any]:
    """Assemble the full fresh reference map used to drive a trade card.

    ``bull_gate`` preserves the engine's existing rule: max(premarket high,
    PDL). ``downside_intermediate`` is the overnight balance high.
    """
    def _r(value: Any) -> Any:
        return round(value, 2) if isinstance(value, (int, float)) else value

    prior = prior_session_levels(daily_bars, today_iso)
    if prior is None:
        raise ValueError(
            f"no completed daily session before {today_iso}; cannot derive PDH/PDL/PDC"
        )
    pm = premarket_levels(intraday_rows, balance_cutoff_min=balance_cutoff_min)
    gate_inputs = [v for v in (pm["premarket_high"], prior["PDL"]) if v is not None]
    bull_gate = max(gate_inputs) if gate_inputs else prior["PDL"]
    return {
        "date": today_iso,
        "symbol": "SPY",
        "PDH": _r(prior["PDH"]),
        "PDL": _r(prior["PDL"]),
        "PDC": _r(prior["PDC"]),
        "prior_session_date": prior["prior_session_date"],
        "premarket_high": _r(pm["premarket_high"]),
        "premarket_low": _r(pm["premarket_low"]),
        "overnight_balance_high": _r(pm["overnight_balance_high"]),
        "bull_gate": _r(bull_gate),
        "gap_target": _r(prior["PDC"]),
        "upper_target": _r(prior["PDH"]),
        "downside_intermediate": _r(pm["overnight_balance_high"]),
        "derivation": {
            "pdh_pdl_pdc": "last completed daily session strictly before today",
            "bull_gate": "max(premarket_high, PDL)",
            "downside_intermediate": (
                f"overnight balance high = max premarket high in "
                f"[04:00, {balance_cutoff_min // 60:02d}:"
                f"{balance_cutoff_min % 60:02d}) ET"
            ),
        },
    }
