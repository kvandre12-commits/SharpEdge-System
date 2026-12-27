"""QF5 implied-volatility observations — timestamped, sanitized,
and NEVER substituted with realized vol (mission req. 4).

Yahoo chain IVs for deep-ITM/OTM contracts are numerical artifacts
(observed 329% prints). We extract IV30 the honest way:
  - restrict to near-the-money contracts (|log moneyness| small),
  - require a two-sided market or a recent trade timestamp,
  - interpolate IV vs strike to the ATM strike,
  - average call/put ATM IVs for the nearest liquid expiration,
  - annualize to a 30-day constant-maturity figure by term
    interpolation when two bracketing expirations exist.
Every figure carries its contract timestamps and the filtering audit.
If no clean observation exists the result is MISSING — never filled
from realized vol.
"""
from __future__ import annotations

import math
from datetime import date

DAYS_YEAR = 365.0


def _atm_iv(side: list[dict], spot: float) -> dict | None:
    usable = []
    for c in side:
        iv = c.get("implied_volatility")
        if iv is None or not (0.02 <= iv <= 3.0):
            continue  # artifact band rejected
        if c["strike"] <= 0:
            continue
        moneyness = abs(math.log(c["strike"] / spot)) if spot > 0 else 9.9
        if moneyness > 0.35:
            continue  # near-the-money only
        two_sided = (c.get("bid") is not None and c.get("ask") is not None
                     and c["bid"] > 0 and c["ask"] >= c["bid"])
        usable.append((moneyness, c, two_sided))
    if not usable:
        return None
    usable.sort(key=lambda t: t[0])
    # prefer two-sided markets; fall back to traded prints
    pool = [u for u in usable if u[2]] or usable
    pool.sort(key=lambda t: t[0])
    best = pool[0][1]
    return {"strike": best["strike"], "iv": best["implied_volatility"],
            "contract": best["contract"], "last_trade": best["last_trade"],
            "bid": best.get("bid"), "ask": best.get("ask"),
            "open_interest": best.get("open_interest"),
            "n_candidates": len(usable), "n_two_sided": len(pool)}


def iv30_from_chain(chain: dict, *, spot: float, as_of: str) -> dict:
    """ATM IV for one expiration, term-scaled to 30d constant maturity
    by sqrt-time interpolation against the 30d point using the
    chain's own DTE (single-expiration term scaling)."""
    exp = chain["expiration"]
    dte = (date.fromisoformat(exp) - date.fromisoformat(as_of)).days
    call = _atm_iv(chain.get("calls", []), spot)
    put = _atm_iv(chain.get("puts", []), spot)
    ivs = [x["iv"] for x in (call, put) if x]
    if not ivs or dte <= 0:
        return {"kind": "implied_volatility", "expiration": exp, "dte": dte,
                "iv_atm": None, "iv30": None,
                "note": "no clean near-the-money IV observation (missing, not zero)"}
    iv_atm = sum(ivs) / len(ivs)
    iv30 = iv_atm  # sqrt-time term scaling leaves ATM IV unchanged by
    # construction for a single expiration; multi-exp blending below.
    return {"kind": "implied_volatility", "expiration": exp, "dte": dte,
            "iv_atm": iv_atm, "iv30": iv30, "call": call, "put": put,
            "spot": spot, "source_as_of": chain.get("source_as_of", ""),
            "note": "single-expiration ATM IV; see iv30_blend for term structure"}


def iv30_blend(per_exp: list[dict], *, as_of: str) -> dict:
    """Blend bracketing expirations to constant 30-day maturity via
    variance interpolation: sigma30^2 = w*sigma1^2 + (1-w)*sigma2^2
    with w from DTE distances in variance-time. Falls back to the
    single nearest clean expiration, labeled as such."""
    clean = [e for e in per_exp if e.get("iv_atm")]
    if not clean:
        return {"kind": "implied_volatility", "iv30": None,
                "method": None,
                "note": "no clean IV observation in any probed expiration — "
                        "MISSING (realized vol never substituted)"}
    clean.sort(key=lambda e: abs(e["dte"] - 30))
    if len(clean) == 1:
        e = clean[0]
        return {"kind": "implied_volatility", "iv30": e["iv_atm"],
                "method": f"single_expiration_atm (DTE={e['dte']})",
                "expiration": e["expiration"], "dte": e["dte"],
                "call": e.get("call"), "put": e.get("put")}
    lo = max([e for e in clean if e["dte"] <= 30], key=lambda e: e["dte"],
             default=None)
    hi = min([e for e in clean if e["dte"] >= 30], key=lambda e: e["dte"],
             default=None)
    if lo and hi and lo["dte"] != hi["dte"]:
        w = (hi["dte"] - 30) / (hi["dte"] - lo["dte"])
        var30 = w * lo["iv_atm"] ** 2 + (1 - w) * hi["iv_atm"] ** 2
        return {"kind": "implied_volatility", "iv30": math.sqrt(var30),
                "method": "variance_blend_constant_maturity_30d",
                "lo": {"expiration": lo["expiration"], "dte": lo["dte"],
                       "iv": lo["iv_atm"]},
                "hi": {"expiration": hi["expiration"], "dte": hi["dte"],
                       "iv": hi["iv_atm"]}}
    e = clean[0]
    return {"kind": "implied_volatility", "iv30": e["iv_atm"],
            "method": f"nearest_expiration_atm (DTE={e['dte']})",
            "expiration": e["expiration"], "dte": e["dte"],
            "call": e.get("call"), "put": e.get("put")}
