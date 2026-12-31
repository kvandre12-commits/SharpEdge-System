"""Setup detection for the SharpEdge cockpit.

Detects the trades the operator actually takes:
  - FAILED BREAKDOWN (bear trap) -> reclaim of a support level -> CALLS bias
  - FAILED BREAKOUT  (bull trap) -> rejection of a resistance level -> PUTS bias
  - EXHAUSTION at the extremes (volume climax / VWAP overextension /
    momentum deceleration / wick rejection)
  - POST-SELLOFF COIL (impulse down -> volatility compression -> tight channel)

Everything is computed from 1-min OHLCV bars + reference levels. Each result
is a dict the cockpit renders as a number-backed card. Detection is
deliberately conservative and "recent" (only flags setups still actionable).
"""

from __future__ import annotations

from failed_break_interpreter import (
    collect_failed_break_events,
    failed_break_setup_card,
)
from level_state_engine import build_level_state_map
from market_data_sources import fetch_yahoo_prior_day_levels
from range_posture import build_range_posture
from reference_geometry import distance_pct
from vwap_posture import build_vwap_posture

RECENT_BARS = 6  # a setup is "actionable" only if it triggered this recently
OR_MINUTES = 30  # opening-range window
AGGREGATE_MINUTES = 5  # coil detector runs on 5m bars built from 1m tape
BB_WINDOW = 20
BB_WIDTH_HISTORY = 50
CHANNEL_LOOKBACK = 8
IMPULSE_LOOKBACK = 8
IMPULSE_SEARCH = 24
COMPRESSION_QUANTILE = 0.2
NARROW_CHANNEL_PCT = 0.003
IMPULSE_DOWN_PCT = 0.007
CONTINUATION_MIN_VS_VWAP = 0.05
CONTINUATION_MIN_MOM = 0.05
CONTINUATION_MIN_VOL_MULT = 1.2
WALL_PROXIMITY_PCT = 0.20
PIN_PROXIMITY_PCT = 0.10
EXHAUSTION_STRETCH_MIN_PCT = 0.40
HANDOFF_LOOKBACK_BARS = 45
HANDOFF_ACCEPTANCE_WINDOW = 3
HANDOFF_MIN_ACCEPTANCE_CLOSES = 2
HANDOFF_MIN_RNG_POS = 45


# ----------------------------- reference levels -----------------------------
def opening_range(bars):
    """(ORH, ORL) from the first OR_MINUTES of the regular session.

    Premarket fallback rows use negative session minutes. Do not let those
    become the official opening range before 09:30, or the cockpit starts
    drawing a fake OR from 04:00 tape. Tiny market-structure crime avoided.
    """
    early = [b for b in bars if 0 <= b[0] < OR_MINUTES]
    if not early:
        early = [b for b in bars if b[0] >= 0][:6] or bars[:6]
    orh = max(b[2] for b in early)
    orl = min(b[3] for b in early)
    return orh, orl


def prior_day():
    """Prior-day high/low/close. Returns {} on any failure (fail-soft)."""
    try:
        levels, _source = fetch_yahoo_prior_day_levels("SPY")
        return levels
    except Exception:
        return {}


def reference_levels(bars):
    orh, orl = opening_range(bars)
    levels = {"ORH": orh, "ORL": orl}
    levels.update(prior_day())
    return levels


# ----------------------------- failed breaks -----------------------------
def detect_failed_breaks(bars, levels):
    """Return canonical failed-break setup-event identity cards.

    Contract doctrine:
    - this is the canonical setup detector for FAILED BREAKDOWN / FAILED
      BREAKOUT identity in the live cockpit pipeline.
    - downstream vector/authority layers may corroborate or ignore that setup,
      but they should not redefine what setup card was emitted here.
    """
    level_order = ("ORL", "PDL", "ORH", "PDH")
    level_states = build_level_state_map(
        bars,
        levels,
        level_names=level_order,
        recent_window=RECENT_BARS,
    )
    events = collect_failed_break_events(
        level_states,
        level_order=level_order,
        recent_bars=RECENT_BARS,
    )
    return [failed_break_setup_card(event) for event in events]


# ----------------------------- exhaustion -----------------------------
_DOWNSIDE_VW_RSI_STATES = {"bullish_divergence", "oversold", "confirming_up"}
_UPSIDE_VW_RSI_STATES = {"bearish_divergence", "overbought", "confirming_down"}


def _volume_weighted_rsi_exhaustion_signal(pa: dict, side: str) -> str:
    packet = (pa or {}).get("volume_weighted_rsi") or {}
    if not packet.get("active"):
        return ""
    if str(packet.get("volume_quality") or "") != "usable":
        return ""
    state = str(packet.get("state") or "")
    value = packet.get("value")
    value_text = f" {float(value):.1f}" if isinstance(value, (int, float)) else ""
    if side == "downside" and state in _DOWNSIDE_VW_RSI_STATES:
        return f"VW-RSI {state.replace('_', ' ')}{value_text}"
    if side == "upside" and state in _UPSIDE_VW_RSI_STATES:
        return f"VW-RSI {state.replace('_', ' ')}{value_text}"
    return ""


def detect_exhaustion(bars, pa):
    """Flag possible exhaustion at the day's extremes. Returns list of cards."""
    out = []
    closes = [b[4] for b in bars]
    vols = [b[5] for b in bars]
    posture = build_range_posture(pa)
    side = str(posture.get("side") or "center")
    at_low = bool(posture.get("is_pressing_edge")) and side == "downside"
    at_high = bool(posture.get("is_pressing_edge")) and side == "upside"
    abs_vs_vwap = float(posture.get("abs_vs_vwap_pct") or 0.0)
    if not (at_low or at_high):
        return out

    # signals
    body = sorted(vols)
    med = body[len(body) // 2] or 1
    climax = (vols[-1] / med) if med else 0
    o, h, low, c = bars[-1][1], bars[-1][2], bars[-1][3], bars[-1][4]
    rng = (h - low) or 1e-9
    lower_wick = (min(o, c) - low) / rng
    upper_wick = (h - max(o, c)) / rng

    # momentum deceleration: last 5 vs prior 5
    def rate(seq):
        return (seq[-1] / seq[0] - 1) * 100 if len(seq) > 1 and seq[0] else 0

    r_now = rate(closes[-5:])
    r_prev = rate(closes[-10:-5]) if len(closes) >= 10 else r_now
    decel = abs(r_now) < abs(r_prev) * 0.6

    base_signals = []
    if climax >= 2.5:
        base_signals.append(f"volume climax {climax:.1f}x")
    if decel:
        base_signals.append(f"momentum fading ({r_prev:+.2f}%->{r_now:+.2f}%)")

    if at_low:
        signals = list(base_signals)
        if lower_wick >= 0.5:
            signals.append(f"long lower wick ({lower_wick * 100:.0f}% of bar)")
        if abs_vs_vwap >= EXHAUSTION_STRETCH_MIN_PCT:
            signals.append(f"stretched {pa['vs_vwap']:+.2f}% from VWAP")
        vw_rsi_signal = _volume_weighted_rsi_exhaustion_signal(pa, "downside")
        if vw_rsi_signal:
            signals.append(vw_rsi_signal)
        if len(signals) >= 2:
            out.append(
                {
                    "tag": "DOWNSIDE EXHAUSTION",
                    "bias": "watch for reversal UP (calls)",
                    "kind": "warn",
                    "detail": "at day lows + " + " + ".join(signals),
                    "score": 50,
                }
            )
    if at_high:
        signals = list(base_signals)
        if upper_wick >= 0.5:
            signals.append(f"long upper wick ({upper_wick * 100:.0f}% of bar)")
        if abs_vs_vwap >= EXHAUSTION_STRETCH_MIN_PCT:
            signals.append(f"stretched {pa['vs_vwap']:+.2f}% from VWAP")
        vw_rsi_signal = _volume_weighted_rsi_exhaustion_signal(pa, "upside")
        if vw_rsi_signal:
            signals.append(vw_rsi_signal)
        if len(signals) >= 2:
            out.append(
                {
                    "tag": "UPSIDE EXHAUSTION",
                    "bias": "watch for reversal DOWN (puts)",
                    "kind": "warn",
                    "detail": "at day highs + " + " + ".join(signals),
                    "score": 50,
                }
            )
    return out


# ----------------------------- volatility compression -----------------------------
def _aggregate_bars(bars, group_size=AGGREGATE_MINUTES):
    grouped = []
    for start in range(0, len(bars), group_size):
        chunk = bars[start : start + group_size]
        if len(chunk) < group_size:
            continue
        grouped.append(
            (
                chunk[-1][0],
                chunk[0][1],
                max(bar[2] for bar in chunk),
                min(bar[3] for bar in chunk),
                chunk[-1][4],
                sum(bar[5] for bar in chunk),
            )
        )
    return grouped


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _stdev(values):
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance**0.5


def _quantile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    frac = pos - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _bollinger_widths(closes, window=BB_WINDOW):
    widths = []
    for end in range(window, len(closes) + 1):
        sample = closes[end - window : end]
        middle = _mean(sample)
        if not middle:
            widths.append(0.0)
            continue
        width = (4 * _stdev(sample)) / middle
        widths.append(width)
    return widths


def read_volatility_structure(bars, pa=None):
    """Describe post-impulse volatility state on 5m bars built from 1m tape."""
    agg = _aggregate_bars(bars)
    state = {
        "timeframe": f"{AGGREGATE_MINUTES}m",
        "source_bars": len(bars),
        "aggregate_bars": len(agg),
        "volatility_state": "unknown",
        "structure_state": "unknown",
        "bias": "neutral",
        "compression": False,
        "narrow_channel": False,
        "impulse_down": False,
        "coil": False,
    }
    if len(agg) < CHANNEL_LOOKBACK + IMPULSE_LOOKBACK:
        return state

    closes = [bar[4] for bar in agg]
    channel = agg[-CHANNEL_LOOKBACK:]
    channel_high = max(bar[2] for bar in channel)
    channel_low = min(bar[3] for bar in channel)
    channel_mid = (channel_high + channel_low) / 2
    last_close = closes[-1]
    channel_pct = (channel_high - channel_low) / last_close if last_close else 0.0
    narrow_channel = channel_pct < NARROW_CHANNEL_PCT

    prev_channel = agg[-2 * CHANNEL_LOOKBACK : -CHANNEL_LOOKBACK]
    prev_mid = (
        (max(bar[2] for bar in prev_channel) + min(bar[3] for bar in prev_channel)) / 2
        if prev_channel
        else channel_mid
    )
    channel_slope_pct = (
        ((channel_mid - prev_mid) / last_close * 100) if last_close else 0.0
    )

    impulse_window = agg[-(CHANNEL_LOOKBACK + IMPULSE_SEARCH) : -CHANNEL_LOOKBACK]
    if not impulse_window:
        impulse_window = agg[:-CHANNEL_LOOKBACK]
    impulse_anchor = (
        max(bar[4] for bar in impulse_window) if impulse_window else last_close
    )
    channel_floor = min(bar[4] for bar in channel)
    impulse_down_pct = (
        ((impulse_anchor - channel_floor) / impulse_anchor) if impulse_anchor else 0.0
    )
    impulse_down = impulse_down_pct > IMPULSE_DOWN_PCT

    widths = _bollinger_widths(closes)
    width_now = widths[-1] if widths else 0.0
    history = widths[-BB_WIDTH_HISTORY:] if widths else []
    width_threshold = _quantile(history, COMPRESSION_QUANTILE) if history else 0.0
    compression = bool(history) and width_now <= width_threshold
    width_slope = width_now - widths[-4] if len(widths) >= 4 else 0.0

    vwap_posture = build_vwap_posture(pa)
    below_vwap = bool(vwap_posture.get("has_downside_control"))
    above_vwap = bool(vwap_posture.get("has_upside_control"))

    if compression and narrow_channel:
        volatility_state = "squeeze"
    elif width_slope < -0.0005:
        volatility_state = "contraction"
    elif width_slope > 0.0005:
        volatility_state = "expansion"
    else:
        volatility_state = "normal"

    if impulse_down and compression and narrow_channel:
        structure_state = "channel_breakout_setup"
    elif narrow_channel:
        structure_state = "narrow_channel"
    elif impulse_down:
        structure_state = "pullback"
    else:
        structure_state = "trend"

    bias = "neutral"
    if impulse_down and (below_vwap or channel_slope_pct < 0):
        bias = "neutral_to_bearish"
    elif impulse_down and (above_vwap or channel_slope_pct > 0):
        bias = "neutral_to_bullish"

    state.update(
        {
            "volatility_state": volatility_state,
            "structure_state": structure_state,
            "bias": bias,
            "compression": compression,
            "bollinger_width_pct": round(width_now * 100, 3),
            "bollinger_width_p20_pct": round(width_threshold * 100, 3),
            "narrow_channel": narrow_channel,
            "channel_high": round(channel_high, 2),
            "channel_low": round(channel_low, 2),
            "channel_pct": round(channel_pct * 100, 3),
            "channel_slope_pct": round(channel_slope_pct, 3),
            "impulse_down": impulse_down,
            "prior_impulse_down_pct": round(impulse_down_pct * 100, 3),
            "coil": impulse_down and compression and narrow_channel,
            "trigger_high": round(channel_high, 2),
            "trigger_low": round(channel_low, 2),
        }
    )
    return state


def _near_wall(spot, op):
    for key, label in (("call_wall", "call wall"), ("put_wall", "put wall")):
        dist = distance_pct(spot, op.get(key))
        if dist is not None and dist < WALL_PROXIMITY_PCT:
            return label, op.get(key), dist
    return None, None, None


def _recent_downside_exhaustion_pivot(bars):
    if len(bars) < HANDOFF_ACCEPTANCE_WINDOW + 2:
        return None
    lows = [bar[3] for bar in bars]
    highs = [bar[2] for bar in bars]
    vols = [bar[5] for bar in bars]
    session_low = min(lows)
    session_range = max(max(highs) - session_low, 1e-9)
    ordered = sorted(vols)
    med = ordered[len(ordered) // 2] or 1
    best = None
    start = max(0, len(bars) - HANDOFF_LOOKBACK_BARS)
    stop = len(bars) - HANDOFF_ACCEPTANCE_WINDOW
    for idx in range(start, stop):
        _minute, open_, high, low, close, volume = bars[idx]
        rng = (high - low) or 1e-9
        lower_wick = (min(open_, close) - low) / rng
        climax = (volume / med) if med else 0.0
        low_pos = ((low - session_low) / session_range) * 100
        if low_pos > 18:
            continue
        if lower_wick < 0.5 and climax < 2.0:
            continue
        bars_ago = len(bars) - 1 - idx
        candidate = {
            "low": low,
            "high": high,
            "close": close,
            "lower_wick": lower_wick,
            "climax": climax,
            "bars_ago": bars_ago,
            "score": (lower_wick * 100) + (climax * 10) - low_pos - bars_ago,
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate
    return best


def detect_negative_gamma_continuation(pa, op, gp, bars=None):
    """Runner-style continuation card that mirrors the execution worldview.

    Conservative by design: negative gamma, above VWAP, positive 15m momentum,
    confirming volume, and clear of immediate wall friction. When a recent
    downside-exhaustion pivot has already reclaimed value, promote the read into
    an explicit handoff card so the operator does not manage a runner like a mere
    VWAP fade.
    """
    if (gp or {}).get("regime") != "negative":
        return None
    spot = float((pa or {}).get("spot") or 0)
    vwap_posture = build_vwap_posture(
        pa,
        bars,
        acceptance_window=HANDOFF_ACCEPTANCE_WINDOW,
        min_acceptance_closes=HANDOFF_MIN_ACCEPTANCE_CLOSES,
    )
    vs_vwap = float(vwap_posture.get("vs_vwap_pct") or 0)
    mom = float((pa or {}).get("mom15") or 0)
    vol = float((pa or {}).get("vol_mult") or 0)
    wall_label, wall_price, wall_dist = _near_wall(spot, op or {})
    if wall_label is not None:
        return None
    if not (
        bool(vwap_posture.get("has_upside_control"))
        and mom > CONTINUATION_MIN_MOM
        and vol >= CONTINUATION_MIN_VOL_MULT
    ):
        return None
    pin = (gp or {}).get("pin")
    pin_dist = distance_pct(spot, pin)
    pivot = _recent_downside_exhaustion_pivot(bars or []) if bars else None
    accepted_above_vwap = bool(vwap_posture.get("accepted_above_vwap"))
    rng_pos = float((pa or {}).get("rng_pos") or 0)
    if (
        pivot
        and accepted_above_vwap
        and rng_pos >= HANDOFF_MIN_RNG_POS
        and spot > pivot["high"]
    ):
        pivot_notes = []
        if pivot["lower_wick"] >= 0.5:
            pivot_notes.append(f"wick {pivot['lower_wick'] * 100:.0f}%")
        if pivot["climax"] >= 2.0:
            pivot_notes.append(f"volume {pivot['climax']:.1f}x")
        detail = (
            f"recent downside exhaustion {pivot['bars_ago']}m ago near ${pivot['low']:.2f}"
            f" ({', '.join(pivot_notes)}) | now {vs_vwap:+.2f}% above VWAP"
            f" | 15m momentum {mom:+.2f}% | volume {vol:.1f}x confirms"
            f" | reclaimed pivot high ${pivot['high']:.2f}"
        )
        if pin_dist is not None:
            detail += f" | pin ${pin:g} is {pin_dist:.2f}% away"
        return {
            "tag": "EXHAUSTION -> RUNNER HANDOFF",
            "bias": "CALLS (reversal promoted to runner)",
            "kind": "ok",
            "detail": detail + " | fade has graduated into continuation",
            "score": 72 + min(int(round(vol * 5)), 10),
        }
    detail = (
        f"negative gamma/OI proxy continuation candidate | price {vs_vwap:+.2f}% above VWAP "
        f"| 15m momentum {mom:+.2f}% | volume {vol:.1f}x confirms"
    )
    if pin_dist is not None:
        detail += f" | pin ${pin:g} is {pin_dist:.2f}% away"
    return {
        "tag": "NEGATIVE GAMMA CONTINUATION",
        "bias": "CALLS (runner continuation)",
        "kind": "ok",
        "detail": detail + " | expansion odds > mean reversion odds",
        "score": 60 + min(int(round(vol * 5)), 10),
    }


def detect_sticky_noise(pa, op, gp):
    """Context card for sticky, low-quality tape that should not be confused
    with a real continuation setup.
    """
    if (gp or {}).get("regime") != "positive":
        return None
    spot = float((pa or {}).get("spot") or 0)
    vwap_posture = build_vwap_posture(pa)
    vs_vwap = float(vwap_posture.get("vs_vwap_pct") or 0)
    mom = float((pa or {}).get("mom15") or 0)
    vol = float((pa or {}).get("vol_mult") or 0)
    pin = (gp or {}).get("pin")
    wall_label, wall_price, wall_dist = _near_wall(spot, op or {})
    pin_dist = distance_pct(spot, pin)

    conditions = []
    if not bool(vwap_posture.get("has_upside_control")):
        conditions.append(f"{vs_vwap:+.2f}% vs VWAP ({vwap_posture.get('state')})")
    if abs(mom) < CONTINUATION_MIN_MOM:
        conditions.append(f"15m momentum {mom:+.2f}% is flat")
    if vol < CONTINUATION_MIN_VOL_MULT:
        conditions.append(f"volume {vol:.1f}x is not confirming")
    if wall_label is not None:
        conditions.append(
            f"price is {wall_dist:.2f}% from {wall_label} ${wall_price:g}"
        )
    if pin_dist is not None and pin_dist < PIN_PROXIMITY_PCT:
        conditions.append(f"pin ${pin:g} is only {pin_dist:.2f}% away")

    if len(conditions) < 3:
        return None
    return {
        "tag": "STICKY NOISE",
        "bias": "stand down / mean reversion only",
        "kind": "warn",
        "detail": "positive gamma/OI proxy chop context | " + " | ".join(conditions),
        "score": 42 + len(conditions),
    }


def detect_volatility_coil(bars, pa=None, state=None):
    """Detect post-selloff compression that is waiting for channel resolution."""
    state = state or read_volatility_structure(bars, pa)
    if not state.get("coil"):
        return None
    width_pct = state.get("bollinger_width_pct", 0.0)
    width_floor = state.get("bollinger_width_p20_pct", 0.0)
    impulse_pct = state.get("prior_impulse_down_pct", 0.0)
    channel_pct = state.get("channel_pct", 0.0)
    channel_high = state.get("channel_high")
    channel_low = state.get("channel_low")
    vwap_note = ""
    if pa and pa.get("vs_vwap") is not None:
        vwap_note = f" | vs VWAP {pa['vs_vwap']:+.2f}%"
    score = 45 + min(int(round(impulse_pct * 10)), 18)
    if state.get("compression"):
        score += 5
    if state.get("narrow_channel"):
        score += 5
    return {
        "tag": "POST-SELLOFF COIL",
        "bias": "NEUTRAL-to-BEARISH | break high = reclaim, lose low = continuation",
        "kind": "warn",
        "detail": (
            f"5m compression after impulse down {impulse_pct:.2f}% | BB width {width_pct:.3f}% "
            f"vs p20 {width_floor:.3f}% | channel ${channel_low:.2f}-${channel_high:.2f} "
            f"({channel_pct:.3f}%) | trigger above ${channel_high:.2f} | "
            f"trigger below ${channel_low:.2f}{vwap_note}"
        ),
        "score": score,
    }

# ----------------------------- covariance / team drive -----------------------------
COV_SYMBOLS_DEFAULT = ("SPY", "QQQ", "NVDA")
COV_WINDOW_BARS = 60        # trailing 1m bars (~1h) for the correlation estimate
COV_MIN_OVERLAP = 30        # need >=30 aligned minutes or stay silent
COV_TEAM_MIN = 0.70         # avg pairwise corr at/above -> TEAM_DRIVE
COV_SPLIT_MAX = -0.20       # avg pairwise corr at/below -> SPLIT_SQUAD
COV_SPREAD_MIN = 0.40       # max-min pairwise corr -> dispersion flag


def _minute_returns(bars, window=COV_WINDOW_BARS):
    """{(session_minute): log-return} for the trailing window of 1m bars."""
    out = {}
    closes = [(b[0], b[4]) for b in bars if b[4]]
    for (m0, c0), (m1, c1) in zip(closes, closes[1:]):
        if c0 > 0 and c1 > 0:
            out[m1] = _log(c1 / c0)
    if len(out) > window:
        keep = sorted(out)[-window:]
        out = {k: out[k] for k in keep}
    return out


def _log(x):
    import math

    return math.log(x)


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / (sxx * syy) ** 0.5


def read_covariance_state(symbol_bars, symbols=COV_SYMBOLS_DEFAULT):
    """Cross-symbol return covariance over trailing 1m bars.

    Answers the football question: is the whole team driving one way
    (high positive covariance = TEAM_DRIVE), is one player freelancing
    (low covariance = FREELANCE), or are units splitting (negative =
    SPLIT_SQUAD, rotation)? Context only — never a trade trigger by
    itself. Fail-soft: returns an 'unknown' state on any shortage.
    """
    state = {
        "state": "unknown",
        "symbols": list(symbols),
        "avg_corr": None,
        "pairs": {},
        "overlap_minutes": 0,
        "spread": None,
        "detail": "insufficient aligned data",
    }
    rets = {}
    for sym in symbols:
        bars = (symbol_bars or {}).get(sym) or []
        r = _minute_returns(bars)
        if len(r) >= COV_MIN_OVERLAP:
            rets[sym] = r
    if len(rets) < 2:
        return state

    pairs = {}
    corrs = []
    syms = sorted(rets)
    overlap = None
    for i, a in enumerate(syms):
        for b in syms[i + 1:]:
            minutes = sorted(set(rets[a]) & set(rets[b]))
            if len(minutes) < COV_MIN_OVERLAP:
                continue
            overlap = len(minutes) if overlap is None else min(overlap, len(minutes))
            c = _pearson([rets[a][m] for m in minutes], [rets[b][m] for m in minutes])
            if c is not None:
                pairs[f"{a}/{b}"] = round(c, 3)
                corrs.append(c)
    if not corrs:
        return state

    avg = sum(corrs) / len(corrs)
    spread = max(corrs) - min(corrs)
    if avg >= COV_TEAM_MIN:
        tag = "TEAM_DRIVE"
    elif avg <= COV_SPLIT_MAX:
        tag = "SPLIT_SQUAD"
    elif spread >= COV_SPREAD_MIN:
        tag = "FREELANCE"
    else:
        tag = "MIXED_DRIVE"
    state.update({
        "state": tag,
        "avg_corr": round(avg, 3),
        "pairs": pairs,
        "overlap_minutes": overlap or 0,
        "spread": round(spread, 3),
        "detail": (
            f"avg corr {avg:.2f} over {overlap or 0}m "
            f"({', '.join(f'{k} {v:+.2f}' for k, v in pairs.items())})"
        ),
    })
    return state


def detect_covariance(symbol_bars, volatility_state=None, symbols=COV_SYMBOLS_DEFAULT):
    """Card for the covariance read. Context card only (kind=info):
    TEAM_DRIVE + rising vol = the drive you ride; FREELANCE in chop =
    one player, tighten up; SPLIT_SQUAD = rotation, respect both sides.
    Returns None on insufficient data (fail-soft, never fabricates)."""
    cov = read_covariance_state(symbol_bars, symbols)
    if cov["state"] == "unknown":
        return None
    vs = (volatility_state or {}).get("volatility_state", "normal")
    tag = cov["state"]
    if tag == "TEAM_DRIVE":
        bias = "team drive — direction confirmed across symbols"
        kind = "info"
        if vs == "expansion":
            bias += "; vol expanding = our best friend"
    elif tag == "SPLIT_SQUAD":
        bias = "rotation/split — units disagree, respect both sides"
        kind = "warn"
    elif tag == "FREELANCE":
        bias = "one player moving alone — idiosyncratic, tighten size"
        kind = "warn"
    else:
        bias = "mixed drive — no team pressure either way"
        kind = "info"
    return {
        "tag": f"COVARIANCE {tag}",
        "bias": bias,
        "kind": kind,
        "detail": f"{cov['detail']} | vol {vs}",
        "score": 3,
        "covariance": cov,
    }


# ----------------------------- liquidity raid absorbed -----------------------------
RAID_RECENT_BARS = 12        # raid+reclaim must be fresh-ish to still matter
RAID_CLIMAX_MIN = 1.8        # raid-bar volume multiple vs median (absorption tell)
RAID_DEPTH_STRONG_PCT = 0.15  # breach depth considered a real raid, not noise
RAID_WALL_PROX_PCT = 0.50    # level within 0.5% of a wall/pin/flip counts as "their level"


def _raid_volume_climax(bars, trigger_price, support=True):
    """Volume multiple on the raid bar (the bar that printed the trigger).

    Absorption signature: the pusher's bar is heavy. Returns (climax, idx)
    or (None, None) when the trigger bar can't be located.
    """
    vols = [b[5] for b in bars if b[5]]
    if not vols:
        return None, None
    ordered = sorted(vols)
    med = ordered[len(ordered) // 2] or 1
    if support:
        idx = min(range(len(bars)), key=lambda i: bars[i][3])
    else:
        idx = max(range(len(bars)), key=lambda i: bars[i][2])
    if abs(bars[idx][3 if support else 2] - trigger_price) > max(0.02 * trigger_price, 1e-9):
        return None, None
    return (bars[idx][5] / med), idx


def detect_raid_absorbed(bars, levels, op=None, dealer=None, pa=None):
    """Fuse failed-break + volume climax + dealer walls into ONE read:

    "someone pushed price to the level THEY wanted to trade at — and got
    absorbed there." The pusher lowers price to their fill level; the
    absorption tell is a heavy-volume raid bar that fails to follow
    through and reclaims fast. Follow the absorber, not the push.

    Inputs are all existing packets (levels, op walls, dealer packet,
    pa vol_mult) — this detector adds no new data fetching.
    Returns a card dict or None. Context/setup hybrid: kind=ok, bias
    follows the reclaim direction (CALLS on downside raid absorbed,
    PUTS on upside raid absorbed). Fail-soft on any missing input.
    """
    try:
        events = detect_failed_breaks(bars, levels)
    except Exception:
        return None
    open_events = [e for e in (events or []) if e.get("entry_window_open")]
    if not open_events:
        return None

    walls = {}
    for src, keys in ((op or {}, ("call_wall", "put_wall")),
                      (dealer or {}, ("actionable_put_wall_strike",
                                       "actionable_call_wall_strike",
                                       "gamma_pin_strike", "gamma_flip_strike",
                                       "max_put_oi_strike", "max_call_oi_strike"))):
        for k in keys:
            v = src.get(k) if isinstance(src, dict) else None
            if isinstance(v, (int, float)) and v > 0:
                walls[k] = float(v)

    best = None
    for ev in open_events:
        state = ev.get("tag", "")
        support = "BREAKDOWN" in state
        trigger = float(ev.get("trigger_price") or 0.0)
        level = float(ev.get("level_price") or 0.0)
        # Cards drop magnitude_pct; derive depth from trigger vs level.
        depth = float(ev.get("magnitude_pct") or 0.0)
        if depth <= 0 and level > 0 and trigger > 0:
            depth = abs(level - trigger) / level * 100.0
        bars_ago = int(ev.get("bars_ago") or 0)
        if bars_ago > RAID_RECENT_BARS or depth < 0.03:
            continue
        climax, _idx = _raid_volume_climax(bars, trigger, support=support)
        vol_mult = float((pa or {}).get("vol_mult") or 0.0)
        eff_climax = max(climax or 0.0, vol_mult)
        # proximity of the RAided level/trigger zone to a dealer wall/pin/flip
        prox = None
        prox_name = None
        for name, w in walls.items():
            for ref in (level, trigger):
                if ref:
                    d = abs(ref - w) / ref * 100.0
                    if prox is None or d < prox:
                        prox, prox_name = d, name
        score = depth * 10.0 + eff_climax * 2.0 - bars_ago * 0.5
        if prox is not None and prox <= RAID_WALL_PROX_PCT:
            score += 5.0
        if depth >= RAID_DEPTH_STRONG_PCT:
            score += 3.0
        if eff_climax >= RAID_CLIMAX_MIN:
            score += 3.0
        cand = {
            "event": ev,
            "climax": round(eff_climax, 2),
            "depth_pct": round(depth, 3),
            "wall_prox_pct": None if prox is None else round(prox, 3),
            "wall_name": prox_name,
            "score": round(score, 2),
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
    if best is None:
        return None

    ev = best["event"]
    support = "BREAKDOWN" in ev.get("tag", "")
    level = float(ev.get("level_price") or 0.0)
    trigger = float(ev.get("trigger_price") or 0.0)
    name = ev.get("level_name") or "level"
    wall_txt = (
        f" | absorber level sits {best['wall_prox_pct']:.2f}% from {best['wall_name']}"
        if best["wall_prox_pct"] is not None and best["wall_prox_pct"] <= RAID_WALL_PROX_PCT
        else " | no dealer wall at the level (price-only read)"
    )
    if support:
        bias = "CALLS (bullish) — raid absorbed, follow the buyer"
        detail = (
            f"pushed through {name} ${level:.2f} to ${trigger:.2f} "
            f"(-{best['depth_pct']:.2f}%), reclaimed {ev.get('bars_ago')}m ago on "
            f"{best['climax']:.1f}x volume — the pusher got filled and got absorbed{wall_txt}"
        )
    else:
        bias = "PUTS (bearish) — raid absorbed, follow the seller"
        detail = (
            f"pushed through {name} ${level:.2f} to ${trigger:.2f} "
            f"(+{best['depth_pct']:.2f}%), rejected {ev.get('bars_ago')}m ago on "
            f"{best['climax']:.1f}x volume — the pusher got filled and got absorbed{wall_txt}"
        )
    return {
        "tag": "LIQUIDITY RAID ABSORBED",
        "bias": bias,
        "kind": "ok",
        "detail": detail,
        "score": best["score"],
        "level_name": name,
        "level_price": round(level, 2),
        "trigger_price": round(trigger, 2),
        "raid": {
            "depth_pct": best["depth_pct"],
            "climax_x": best["climax"],
            "wall_prox_pct": best["wall_prox_pct"],
            "wall_name": best["wall_name"],
            "bars_ago": ev.get("bars_ago"),
            "side": "downside" if support else "upside",
        },
    }
