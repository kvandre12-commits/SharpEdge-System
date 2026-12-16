"""Pure price/volume detectors for the divergence scanner.

Everything here is a pure function of daily bars knowable at the close of
bar ``t``. No lookahead: features for date T use only bars with date <= T,
and backtest entries execute at T+1 open (house rule, see fvg/ detector).

Bars are dicts/lists with keys: date (YYYY-MM-DD), open, high, low, close,
volume. Benchmark bars use the same shape.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

DEFAULT_PRESETS: dict[str, Any] = {
    "near_low_pct": 0.10,          # within 10% of 52w low == "approaching new lows"
    "drawdown_alert_pct": 0.25,    # >=25% below 52w high counts as a real drawdown
    "rs_window": 63,               # ~3 months for RS slope
    "rs_slope_window": 21,         # slope of RS ratio over trailing month
    "vol_climax_mult": 2.0,        # volume climax vs 20d median
    "capitulation_lookback": 5,    # climax within last 5 sessions
    "min_price": 5.0,              # penny-stock guard
    "min_dollar_volume_20d": 5_000_000.0,
    "min_bars": 260,
}

# Locked first-run presets. Changing these after seeing results = goalpost
# moving; see docs/NEW_LOWS_DIVERGENCE_METHODOLOGY.md graduation ladder.
PRESETS = dict(DEFAULT_PRESETS)


def _closes(bars: Sequence[Mapping[str, Any]]) -> list[float]:
    return [float(b["close"]) for b in bars]


def _volumes(bars: Sequence[Mapping[str, Any]]) -> list[float]:
    return [float(b.get("volume") or 0.0) for b in bars]


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def _lin_slope(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(xs)
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(xs)) / den


def _ret(closes: list[float], n: int) -> float | None:
    if len(closes) <= n or closes[-1 - n] == 0:
        return None
    return closes[-1] / closes[-1 - n] - 1.0


def pct_from_52w_low(price: float, low_52w: float) -> float | None:
    """Distance above the 52-week low. 0.0 == sitting on the low."""
    if low_52w <= 0:
        return None
    return price / low_52w - 1.0


@dataclass
class PriceFeatures:
    symbol: str
    as_of: str
    close: float
    low_52w: float
    high_52w: float
    pct_above_52w_low: float | None
    pct_below_52w_high: float | None
    drawdown_52w: float | None           # negative or 0
    ret_21d: float | None
    ret_63d: float | None
    ret_126d: float | None
    ret_252d: float | None
    rs_63d: float | None                  # sym ret minus bench ret over 63d
    rs_slope_21d: float | None            # slope of (sym/bench) ratio, per day
    rs_slope_63d: float | None
    vol_mult_3d: float | None             # mean vol last 3d / median vol 20d prior
    vol_climax_5d: bool                   # any >=climax_mult bar in last 5 sessions
    vol_climax_mult_5d: float             # max vol ratio in last 5 sessions
    down_day_vol_ratio: float | None      # avg vol on down days / up days, 20d
    dollar_volume_20d: float | None
    rolling_252_low_new: bool             # close within 1% of trailing 252d low
    bench_ret_63d: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_price_features(
    symbol: str,
    bars: Sequence[Mapping[str, Any]],
    benchmark_bars: Sequence[Mapping[str, Any]] | None = None,
    presets: Mapping[str, Any] | None = None,
) -> PriceFeatures | None:
    """Trailing features as of the LAST bar in ``bars`` (knowable at that close).

    Returns None if there is not enough history (min_bars). Caller in the
    backtest slices bars[:t+1] so the same function serves live + history.
    """
    p = {**PRESETS, **(presets or {})}
    if len(bars) < int(p["min_bars"]):
        return None
    closes = _closes(bars)
    vols = _volumes(bars)
    close = closes[-1]
    window = closes[-252:] if len(closes) >= 252 else closes
    low_52w = min(float(b["low"]) for b in bars[-252:])
    high_52w = max(float(b["high"]) for b in bars[-252:])
    trail_low = min(window)

    pct_above = pct_from_52w_low(close, low_52w)
    below_high = (close / high_52w - 1.0) if high_52w > 0 else None

    # --- benchmark-aligned relative strength (align on shared dates) ---
    bench_ret_63 = rs_63 = rs_slope_21 = rs_slope_63 = None
    if benchmark_bars:
        bmap = {str(b["date"]): float(b["close"]) for b in benchmark_bars}
        pairs = [
            (float(b["close"]), bmap[str(b["date"])])
            for b in bars
            if str(b["date"]) in bmap and bmap[str(b["date"])] > 0
        ]
        if len(pairs) >= int(p["rs_window"]) + 5:
            ratio = [c / bc for c, bc in pairs]
            w = int(p["rs_window"])
            sw = int(p["rs_slope_window"])
            rs_slope_21 = _lin_slope(ratio[-sw:]) / ratio[-1] if ratio[-1] else None
            rs_slope_63 = _lin_slope(ratio[-w:]) / ratio[-1] if ratio[-1] else None
            s0, b0 = pairs[-1 - w]
            if s0 > 0 and b0 > 0:
                bench_ret_63 = pairs[-1][1] / b0 - 1.0
                rs_63 = (pairs[-1][0] / s0 - 1.0) - bench_ret_63

    # --- volume / capitulation texture ---
    prior_vol = vols[-23:-3] if len(vols) >= 23 else vols[:-3]
    med_vol = _median([v for v in prior_vol if v > 0]) if prior_vol else 0.0
    last3 = vols[-3:]
    vol_mult_3d = (_mean(last3) / med_vol) if med_vol > 0 and last3 else None
    climax = float(p["vol_climax_mult"])
    ratios = [(v / med_vol) if med_vol > 0 else 0.0 for v in vols[-int(p["capitulation_lookback"]):]]
    vol_climax_5d = bool(ratios) and max(ratios) >= climax
    vol_climax_mult_5d = max(ratios) if ratios else 0.0

    rets20 = [closes[i] / closes[i - 1] - 1.0 for i in range(len(closes) - 20, len(closes)) if closes[i - 1] > 0]
    v20 = vols[-20:]
    up_v = [v for v, r in zip(v20, rets20) if r > 0]
    dn_v = [v for v, r in zip(v20, rets20) if r < 0]
    down_day_vol_ratio = (_mean(dn_v) / _mean(up_v)) if up_v and dn_v and _mean(up_v) > 0 else None

    dv20 = _mean([c * v for c, v in zip(closes[-20:], vols[-20:])]) if vols else None

    notes: list[str] = []
    if pct_above is not None and pct_above <= float(p["near_low_pct"]):
        notes.append("near_52w_low")
    if vol_climax_5d:
        notes.append("volume_climax_5d")

    return PriceFeatures(
        symbol=symbol,
        as_of=str(bars[-1]["date"]),
        close=close,
        low_52w=low_52w,
        high_52w=high_52w,
        pct_above_52w_low=pct_above,
        pct_below_52w_high=below_high,
        drawdown_52w=below_high,
        ret_21d=_ret(closes, 21),
        ret_63d=_ret(closes, 63),
        ret_126d=_ret(closes, 126),
        ret_252d=_ret(closes, 252),
        rs_63d=rs_63,
        rs_slope_21d=rs_slope_21,
        rs_slope_63d=rs_slope_63,
        vol_mult_3d=vol_mult_3d,
        vol_climax_5d=vol_climax_5d,
        vol_climax_mult_5d=vol_climax_mult_5d,
        down_day_vol_ratio=down_day_vol_ratio,
        dollar_volume_20d=dv20,
        rolling_252_low_new=bool(trail_low > 0 and close <= trail_low * 1.01),
        bench_ret_63d=bench_ret_63,
        notes=notes,
    )


def rs_vs_benchmark(
    bars: Sequence[Mapping[str, Any]],
    benchmark_bars: Sequence[Mapping[str, Any]],
    window: int = 63,
) -> float | None:
    """Standalone RS helper: sym return minus benchmark return over window."""
    bmap = {str(b["date"]): float(b["close"]) for b in benchmark_bars}
    pairs = [
        (float(b["close"]), bmap[str(b["date"])])
        for b in bars
        if str(b["date"]) in bmap and bmap[str(b["date"])] > 0
    ]
    if len(pairs) <= window:
        return None
    s0, b0 = pairs[-1 - window]
    if s0 <= 0 or b0 <= 0:
        return None
    return (pairs[-1][0] / s0 - 1.0) - (pairs[-1][1] / b0 - 1.0)
