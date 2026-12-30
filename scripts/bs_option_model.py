#!/usr/bin/env python3
"""Minimal Black-Scholes pricer + greeks (stdlib only). MODEL, not fills.

Exists so the executability study can DERIVE an option's leverage (alpha) and
decay (theta) from {spot, vol, DTE, strike} instead of hand-stating them. Only
the pieces we need: european price, delta, gamma, one-day theta. No dividends,
flat rate. European puts/calls on a non-dividend underlier are plenty for a
same-session leverage/decay estimate, and keeping it tiny keeps it honest.
"""

from __future__ import annotations

import math

TRADING_DAYS = 252


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(s: float, k: float, t: float, r: float, sigma: float) -> tuple[float, float]:
    vt = sigma * math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / vt
    return d1, d1 - vt


def bs_price(s: float, k: float, t: float, r: float, sigma: float, kind: str) -> float:
    """European option price. kind in {'call','put'}."""
    if t <= 0:
        return max(0.0, (s - k) if kind == "call" else (k - s))
    d1, d2 = _d1_d2(s, k, t, r, sigma)
    disc = math.exp(-r * t)
    if kind == "call":
        return s * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
    return k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1)


def bs_delta(s: float, k: float, t: float, r: float, sigma: float, kind: str) -> float:
    d1, _ = _d1_d2(s, k, t, r, sigma)
    return _norm_cdf(d1) if kind == "call" else _norm_cdf(d1) - 1.0


def bs_gamma(s: float, k: float, t: float, r: float, sigma: float) -> float:
    d1, _ = _d1_d2(s, k, t, r, sigma)
    return _norm_pdf(d1) / (s * sigma * math.sqrt(t))


def bs_theta_per_day(
    s: float, k: float, t: float, r: float, sigma: float, kind: str
) -> float:
    """Decay over ONE trading day, as a positive $ amount lost (reprice at t-1d)."""
    dt = 1.0 / TRADING_DAYS
    return bs_price(s, k, t, r, sigma, kind) - bs_price(
        s, k, max(t - dt, 1e-9), r, sigma, kind
    )
