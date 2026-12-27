"""QUANT FORGE III — transaction-cost & microstructure modeling.

QF-II used a flat (2bps commission + 1bps slippage). QF-III replaces
the flat fiction with a three-component model, all parameters
measured or stated per dataset:

  cost(position_change) =
      basis_bps                       (commission/fees, flat)
    + spread_proxy_bps                (quoted-spread proxy)
    + impact: lambda * |trade_$| / ADV_$   (Amihud-style linear impact)

Spread proxy: SPY 15m bars carry no quotes. Corwin-Schultz (2012)
high-low spread estimator per session gives a per-session spread
estimate from OHLC alone -- an ESTIMATED quantity, labeled as such,
with its known biases (it assumes geometric Brownian motion; on
15m SPY bars it typically recovers a few bps). Alternative: Roll
(1984) effective spread from serial covariance of returns
(negative-variance sessions -> zero estimate, recorded).

Impact lambda: calibrated assumption, STATED (default 0.1: a trade
of 10% ADV moves price 1%). Sensitivity is reported by re-running
the strategy at lambda in {0, 0.1, 0.5} -- costs are never tuned
after seeing results (preregistered grid).

All cost models are applied BAR-BY-BAR inside strategy kernels;
gross and each cost component are reported separately. Positive
gross is never alpha. Research only.
"""
from __future__ import annotations

import math
import statistics

BASIS_DEFAULT_BPS = 2.0
LAMBDA_GRID = (0.0, 0.1, 0.5)


def corwin_schultz_spread_bps(highs: list[float], lows: list[float]) -> float:
    """Per-session Corwin-Schultz spread estimate (bps of mid).

    alpha = (sqrt(2*beta)-sqrt(beta))/(3-2*sqrt(2)) ... standard form:
      beta = (ln(H/L))^2 summed pairs; alpha from beta1/beta2 (2-bar);
      S = 2*(exp(alpha)-1)/(1+exp(alpha)). Two-day overlapping pairs
    require 2-session windows; here we take consecutive-bar pairs
    WITHIN the session as the practical adaptation (bars are 15m;
    the estimator's high-low overlap logic still applies per pair,
    with bias acknowledged in the label).
    """
    if len(highs) < 3 or len(lows) < 3:
        return 0.0
    def _beta(hs, ls):
        return sum((math.log(h / l)) ** 2 for h, l in zip(hs, ls) if h > 0 and l > 0)
    b1 = _beta(highs, lows)
    b2 = _beta(highs[1:], lows[:-1]) + _beta(highs[:-1], lows[1:])
    # alpha uses log-ratio of the two beta estimates scaled by pair counts
    n1 = max(len(highs), 1)
    alpha_num = math.sqrt(max(2 * b2 / max(n1, 1), 0.0)) - math.sqrt(max(b1 / max(n1, 1), 0.0))
    alpha_den = 3.0 - 2.0 * math.sqrt(2.0)
    alpha = alpha_num / alpha_den if alpha_den else 0.0
    alpha = max(min(alpha, 1.0), 0.0)
    spread = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
    # clamp to a sane microstructure range for liquid SPY 15m (0..50bps);
    # clamping is stated, raw value recorded by caller if needed
    return min(spread * 1e4, 50.0)


def roll_spread_bps(closes: list[float]) -> float:
    """Roll (1984) effective spread from return serial covariance.
    Negative covariance -> spread = 2*sqrt(-cov) (bps); else 0.0."""
    if len(closes) < 4:
        return 0.0
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))
            if closes[i - 1] > 0]
    if len(rets) < 3:
        return 0.0
    m = statistics.fmean(rets)
    cov = sum((rets[i] - m) * (rets[i - 1] - m) for i in range(1, len(rets))) / (len(rets) - 1)
    if cov >= 0:
        return 0.0
    return min(2.0 * math.sqrt(-cov) * 1e4, 50.0)


def session_cost_model(rows15m_session: list[list], *, basis_bps: float = BASIS_DEFAULT_BPS,
                       lam: float = 0.1, notional_usd: float = 1_000_000.0) -> dict:
    """Estimate per-session cost components from one session's bars.
    Row layout: [ts, session_date, o, h, l, c, v]. ADV proxied by the
    session's own dollar volume (single-session ADV -- stated proxy;
    multi-session ADV belongs to the dataset audit, not one session).
    """
    highs = [float(r[3]) for r in rows15m_session]
    lows = [float(r[4]) for r in rows15m_session]
    closes = [float(r[5]) for r in rows15m_session]
    vols = [float(r[6] or 0.0) for r in rows15m_session]
    cs = corwin_schultz_spread_bps(highs, lows)
    roll = roll_spread_bps(closes)
    dollar_vol = sum(c * v for c, v in zip(closes, vols))
    adv_proxy = dollar_vol if dollar_vol > 0 else 1.0
    impact_bps_full = lam * (notional_usd / adv_proxy) * 1e4  # per unit position change
    return {"cs_spread_bps": round(cs, 3), "roll_spread_bps": round(roll, 3),
            "spread_proxy_bps": round((cs + roll) / 2.0, 3),
            "basis_bps": basis_bps, "lambda": lam,
            "impact_bps_per_full_turn": round(impact_bps_full, 3),
            "session_dollar_volume": round(dollar_vol, 2),
            "estimator_note": "CS(high-low pairs) + Roll(serial cov), averaged; "
                              "both are estimators with stated biases; clamped <=50bps"}


def bar_cost_rate(*, basis_bps: float, spread_bps: float, impact_bps_per_turn: float,
                  position_change: float) -> float:
    """Cost as a return fraction for one bar's position change."""
    return (basis_bps + spread_bps) / 1e4 * abs(position_change) + \
        impact_bps_per_turn / 1e4 * abs(position_change)


def flat_cost_rate(bps: float = 3.0) -> float:
    """QF-II flat model, kept as labeled sensitivity only."""
    return bps / 1e4
