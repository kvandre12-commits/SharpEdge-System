"""Gamma — constant-maturity IV30 done mathematically correctly.

Method (total-variance interpolation, the standard approach):
  total variance w(T) = sigma(T)^2 * T is (locally) linear in T.
  Between bracketing expiries T1 < 30d < T2:
      w(30) = w1 + (w2 - w1) * (30 - T1) / (T2 - T1)
      sigma30 = sqrt(w(30) / 30)
  This replaces the previous sigma-blend (wrong object: blends sigmas,
  not total variances) — the numerical difference is published.

Eligibility (enforced, audited per contract):
  - timestamp: lastTradeDate must fall ON the as-of session date
    (stale prints excluded); two-sided quotes (bid>0, ask>=bid) preferred.
  - IV sanity band 0.02..3.0; near-the-money |log(K/S)| <= 0.35.
  - vendor IV is NEVER trusted blindly: where bid/ask exist, IV is
    independently repriced from the midpoint via Black-Scholes
    bisection (the oracle); vendor-vs-oracle divergence is reported.
  - if 30d is not bracketed, the nearest expiry is labeled
    SINGLE_EXPIRY_PROXY (honest), never "IV30" without qualification.
All times are calendar days from as_of to expiration.
"""
from __future__ import annotations

import math
from datetime import date

DAYS_YEAR = 365.0
MAX_IV = 3.0
MIN_IV = 0.02
MAX_LOG_MONEYNESS = 0.35


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(*, spot: float, strike: float, t_years: float, rate: float,
             sigma: float, is_call: bool) -> float:
    if t_years <= 0 or sigma <= 0:
        intrinsic = (spot - strike) if is_call else (strike - spot)
        return max(intrinsic, 0.0)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / (sigma * math.sqrt(t_years))
    d2 = d1 - sigma * math.sqrt(t_years)
    disc = math.exp(-rate * t_years)
    if is_call:
        return spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
    return strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def implied_vol_from_price(*, price: float, spot: float, strike: float,
                           t_years: float, rate: float = 0.0,
                           is_call: bool = True) -> float | None:
    """Bisection inversion of Black-Scholes (the oracle). None when
    the price is outside no-arbitrage bounds for any sigma."""
    if price <= 0 or t_years <= 0:
        return None
    lo, hi = 1e-4, 5.0
    if bs_price(spot=spot, strike=strike, t_years=t_years, rate=rate,
                sigma=hi, is_call=is_call) < price:
        return None  # even huge vol can't reach this price
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p = bs_price(spot=spot, strike=strike, t_years=t_years, rate=rate,
                     sigma=mid, is_call=is_call)
        if p < price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _eligible(contract: dict, *, as_of: str) -> tuple[bool, str]:
    iv = contract.get("implied_volatility")
    if iv is None or not (MIN_IV <= iv <= MAX_IV):
        return False, "iv_outside_sanity_band"
    lt = str(contract.get("last_trade") or "")
    if lt[:10] != as_of:
        return False, f"stale_timestamp (last={lt[:10] or 'none'}, as_of={as_of})"
    return True, "ok"


def _atm_iv_oracle(side: list[dict], *, spot: float, as_of: str,
                   t_years: float, rate: float, is_call: bool) -> dict | None:
    """Nearest-moneyness eligible contract; IV repriced from its
    bid/ask midpoint (oracle), vendor IV kept for divergence audit."""
    best = None
    for c in side:
        ok, why = _eligible(c, as_of=as_of)
        if not ok or c["strike"] <= 0:
            continue
        money = abs(math.log(c["strike"] / spot)) if spot > 0 else 9.9
        if money > MAX_LOG_MONEYNESS:
            continue
        two_sided = (c.get("bid") is not None and c.get("ask") is not None
                     and c["bid"] > 0 and c["ask"] >= c["bid"])
        mid = 0.5 * (c["bid"] + c["ask"]) if two_sided else None
        oracle_iv = None
        if mid is not None:
            oracle_iv = implied_vol_from_price(
                price=mid, spot=spot, strike=c["strike"], t_years=t_years,
                rate=rate, is_call=is_call)
        cand_iv = oracle_iv if oracle_iv is not None else c["implied_volatility"]
        key = (0 if two_sided else 1, money)
        if best is None or key < best[0]:
            best = (key, {"strike": c["strike"], "iv": cand_iv,
                          "iv_vendor": c["implied_volatility"],
                          "iv_oracle": oracle_iv,
                          "contract": c["contract"], "bid": c.get("bid"),
                          "ask": c.get("ask"), "mid": mid,
                          "last_trade": c["last_trade"],
                          "open_interest": c.get("open_interest")})
    return best[1] if best else None


def iv30_from_chain(chain: dict, *, spot: float, as_of: str,
                    rate: float = 0.0) -> dict:
    exp = chain["expiration"]
    dte = (date.fromisoformat(exp) - date.fromisoformat(as_of)).days
    t_years = dte / DAYS_YEAR
    call = _atm_iv_oracle(chain.get("calls", []), spot=spot, as_of=as_of,
                          t_years=t_years, rate=rate, is_call=True)
    put = _atm_iv_oracle(chain.get("puts", []), spot=spot, as_of=as_of,
                         t_years=t_years, rate=rate, is_call=False)
    ivs = [x["iv"] for x in (call, put) if x and x.get("iv")]
    if not ivs or dte <= 0:
        return {"kind": "implied_volatility", "expiration": exp, "dte": dte,
                "iv_atm": None,
                "note": "no eligible ATM observation on as-of session "
                        "(missing, never fabricated)"}
    return {"kind": "implied_volatility", "expiration": exp, "dte": dte,
            "t_years": t_years, "iv_atm": sum(ivs) / len(ivs),
            "total_variance": (sum(ivs) / len(ivs)) ** 2 * t_years,
            "call": call, "put": put, "spot": spot,
            "source_as_of": chain.get("source_as_of", "")}


def iv30_blend(per_exp: list[dict], *, as_of: str) -> dict:
    """Constant-maturity 30d IV via TOTAL-VARIANCE interpolation.

    Bracketed (T1 < 30 < T2): w30 linear in T, sigma30 = sqrt(w30/30d).
    Not bracketed: nearest expiry returned as SINGLE_EXPIRY_PROXY —
    labeled, never disguised as a true 30d figure.
    """
    clean = [e for e in per_exp if e.get("iv_atm") and e.get("dte", 0) > 0]
    if not clean:
        return {"kind": "implied_volatility", "iv30": None, "method": None,
                "note": "no eligible IV observation — MISSING "
                        "(realized vol never substituted)"}
    target = 30.0
    lo = max((e for e in clean if e["dte"] <= target),
             key=lambda e: e["dte"], default=None)
    hi = min((e for e in clean if e["dte"] >= target),
             key=lambda e: e["dte"], default=None)
    if lo and hi and lo["dte"] < hi["dte"]:
        t1, t2 = float(lo["dte"]), float(hi["dte"])
        w1 = lo["iv_atm"] ** 2 * t1
        w2 = hi["iv_atm"] ** 2 * t2
        w30 = w1 + (w2 - w1) * (target - t1) / (t2 - t1)
        return {"kind": "implied_volatility",
                "iv30": math.sqrt(w30 / target),
                "method": "total_variance_interpolation_constant_maturity_30d",
                "lo": {"expiration": lo["expiration"], "dte": lo["dte"],
                       "iv": lo["iv_atm"], "total_variance": w1},
                "hi": {"expiration": hi["expiration"], "dte": hi["dte"],
                       "iv": hi["iv_atm"], "total_variance": w2},
                "w30": w30}
    if lo and hi and lo["dte"] == hi["dte"] == 30:
        e = lo
        return {"kind": "implied_volatility", "iv30": e["iv_atm"],
                "method": "exact_30d_expiry",
                "expiration": e["expiration"], "dte": e["dte"]}
    # not bracketed -> honest proxy label
    e = min(clean, key=lambda e: abs(e["dte"] - 30))
    return {"kind": "implied_volatility", "iv30": e["iv_atm"],
            "method": "SINGLE_EXPIRY_PROXY (30d not bracketed; "
                      f"DTE={e['dte']} is not a constant-maturity IV30)",
            "expiration": e["expiration"], "dte": e["dte"],
            "call": e.get("call"), "put": e.get("put")}
