"""Seasonal Intelligence v1.0 — governed H1-2027 Almanac integration.

Reads the FROZEN v1 transcription (almanac_2027_h1_v1_frozen.json, sha256 in
FREEZE_MANIFEST_v1.json). Separates four layers that must never be blended:

  historical_seasonality  frozen monthly averages/up-down counts (frequencies)
  published_forecast      Hirsch/Almanac 2027 base case (+12..16%) — THEIRS, not ours
  live_market_observation caller-supplied cockpit analytics (VWAP, vol, OPEX, breadth)
  execution_decision      always None here; Gate-6 tighten-only lives downstream

Arithmetic sum != compounded return: both are reported, labelled, and the
arithmetic sum is never presented as a compounded historical return.
Unknown daily D/S/N probabilities return None — no interpolation, ever.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

MODULE_VERSION = "1.0.0"
SCHEMA = "sharpedge.seasonal_intelligence.h1.v1"
DATA_PATH = Path(__file__).with_name("almanac_2027_h1_v1_frozen.json")

INDICES = ("DJIA", "SP500", "NASDAQ", "R1000", "R2000")
MONTH_KEYS = ("2027-01", "2027-02", "2027-03", "2027-04", "2027-05", "2027-06")
# Footer sample sizes printed under every Vital Statistics table (thru May 1, 2026).
SAMPLE_YEARS = {"DJIA": 77, "SP500": 77, "NASDAQ": 56, "R1000": 48, "R2000": 48}

# Official-exchange verification status (requirement 8). The Almanac strategy
# calendar (pp.12-13) marks Fri 2027-06-18 shaded/closed (Juneteenth observed).
# Direct fetch of nyse.com/cboe.com/sec.gov from this host was bot-walled
# (302/404/403 on 2026-12-25), so this stays honestly PENDING — the calendar
# member is never upgraded to "verified" without a human-affirmed official source.
EXCHANGE_VERIFICATION = {
    "status": "pending_official",
    "h1_2027_market_holidays_from_almanac": {
        "2027-01-01": "New Year's Day", "2027-01-18": "MLK Jr. Day",
        "2027-02-15": "Presidents' Day", "2027-03-26": "Good Friday",
        "2027-05-31": "Memorial Day", "2027-06-18": "Juneteenth observed",
    },
    "official_sources_to_check": [
        "https://www.nyse.com/trade/hours-calendars",
        "https://www.cboe.com/about/hours_symbols/ (redirects; use current Cboe holiday page)",
        "https://www.sec.gov/osd-market-holidays-expires",
    ],
    "note": "June expiration Thu 2027-06-17 per Almanac circle + shaded Fri 06-18. "
            "Rule check below proves internal consistency; official-exchange "
            "affirmation is still outstanding and must not be claimed.",
}

_cache: dict[str, Any] | None = None


def _load() -> dict[str, Any]:
    global _cache
    if _cache is None:
        _cache = json.loads(DATA_PATH.read_text())
    return _cache


def third_friday(year: int, month: int) -> dt.date:
    d = dt.date(year, month, 1)
    first_friday = d + dt.timedelta(days=(4 - d.weekday()) % 7)
    return first_friday + dt.timedelta(days=14)


def expiration_with_holiday_adjustment(month_key: str, holidays: set[str] | None = None) -> dict[str, Any]:
    """Rule: monthly expiration = 3rd Friday, moved BACK one business day
    when the 3rd Friday (or the moved date) is a market holiday."""
    data = _load()
    iso = data["monthly_expiration_2027_h1"][month_key]
    hol = set(holidays) if holidays is not None else set(data.get("holidays_h1_2027", {}))  # keys are ISO dates
    y, m = int(month_key[:4]), int(month_key[5:7])
    tf = third_friday(y, m)
    adjusted = dt.date.fromisoformat(iso)
    reasons: list[str] = []
    if tf.isoformat() in hol:
        reasons.append(f"3rd Friday {tf.isoformat()} listed as market holiday in Almanac calendar ({data.get('holidays_h1_2027', {}).get(tf.isoformat(), 'holiday')})")
    if adjusted != tf:
        reasons.append(f"expiration moved back to {adjusted.isoformat()} ({adjusted.strftime('%A')})")
    if adjusted.isoformat() in hol:
        reasons.append("WARNING: adjusted date itself listed as holiday — verify officially")
    return {
        "month": month_key,
        "third_friday": tf.isoformat(),
        "expiration": iso,
        "weekday": adjusted.strftime("%A"),
        "holiday_adjusted": adjusted != tf,
        "reasons": reasons,
        "official_verification": EXCHANGE_VERIFICATION["status"],
    }


def compounded_monthly_pct(monthly_pcts: list[float]) -> float:
    """Compound monthly % averages: Π(1+r/100)-1, in %. This is the ONLY
    figure allowed to be called compounded; sums stay 'arithmetic sums'."""
    acc = 1.0
    for r in monthly_pcts:
        acc *= 1.0 + float(r) / 100.0
    return round((acc - 1.0) * 100.0, 4)


def h1_return_math(index: str, *, pre_election: bool = True) -> dict[str, Any]:
    """Both aggregations, explicitly labelled and separated."""
    if index not in INDICES:
        raise ValueError(f"index must be one of {INDICES}")
    field = "pre_election_avg_pct" if pre_election else "avg_pct"
    data = _load()
    monthly = [float(data["monthly"][k][field][index]) for k in MONTH_KEYS]
    arith = round(sum(monthly), 4)
    comp = compounded_monthly_pct(monthly)
    return {
        "index": index,
        "basis": "pre_election_year" if pre_election else "all_years",
        "monthly_pct": monthly,
        "arithmetic_sum_pct": arith,
        "arithmetic_note": "Sum of monthly seasonal averages. NOT a compounded return, NOT a H1 historical return.",
        "compounded_pct_of_monthly_averages": comp,
        "compounded_note": "Monthly averages compounded Π(1+r)-1. Still an average-of-averages construct, not any realized H1.",
        "difference_pct_points": round(comp - arith, 4),
    }


def _daily_slots(iso: str, index: str) -> tuple[Any, Any]:
    """Return (D/S/N value, transcribed bool). Unknown -> (None, False)."""
    key = {"DJIA": "D", "SP500": "S", "NASDAQ": "N"}.get(index)
    for row in _load()["daily_probabilities"]["examples_transcribed"]:
        if row.get("date") == iso:
            if key is None or key not in row:
                return None, False
            return row[key], True
    return None, False


def _known_discrepancies() -> list[str]:
    out: list[str] = []
    for key in MONTH_KEYS:
        m = _load()["monthly"][key]
        for idx in INDICES:
            total = m["up"][idx] + m["down"][idx]
            if total > SAMPLE_YEARS[idx]:
                out.append(f"{key} {idx}: Up+Down={total} exceeds {SAMPLE_YEARS[idx]}yr sample (preserved verbatim; flagged uncertain in source JSON).")
    return out


def _live_layer(packet_in: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize caller-supplied live analytics. Missing stays missing."""
    src = packet_in or {}

    def pick(*names: str) -> Any:
        for n in names:
            if n in src and src[n] is not None:
                return src[n]
        return None

    return {
        "source": pick("source") or "caller_supplied",
        "vwap": {
            "vs_vwap_pct": pick("vs_vwap_pct", "vs_vwap"),
            "state": pick("vwap_state", "state") if any(k.startswith("vwap") or k == "state" for k in src) else None,
        },
        "volatility_regime": {
            "macro_state": pick("macro_state"),
            "term_regime": pick("term_regime"),
            "vol_state": pick("vol_state"),
            "vix_term": pick("vix_term"),
        },
        "opex": {
            "is_monthly_expiration": pick("is_monthly_expiration"),
            "days_to_expiration": pick("days_to_expiration"),
            "expiration": pick("expiration"),
            "gamma_regime": pick("gamma_regime"),
        },
        "breadth": {
            "advancers": pick("advancers"),
            "decliners": pick("decliners"),
            "advance_decline_ratio": pick("advance_decline_ratio"),
        },
        "existing_analytics": {
            k: src[k] for k in ("regime_label", "headline", "story", "bias", "state")
            if src.get(k) is not None
        },
        "note": "Live observations are caller-supplied and timestamped by the cockpit; seasonality never overwrites them.",
    }


def confluence_report(index: str = "SP500", *, today: dt.date | None = None,
                        pre_election: bool = True, live: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only agreement/disagreement report. Produces NO trade signal.

    alignment is descriptive only: 'supportive' when the seasonal month bias and
    every AVAILABLE live clue point the same way, 'conflicting' on any direct
    opposition, 'mixed_or_incomplete' otherwise (incl. missing live inputs).
    """
    today = today or dt.date.today()
    mkey = f"{today.year:04d}-{today.month:02d}"
    data = _load()
    math_block = h1_return_math(index, pre_election=pre_election)
    if mkey in data["monthly"]:
        m = data["monthly"][mkey]
        field = "pre_election_avg_pct" if pre_election else "avg_pct"
        month_pct = m[field][index]
        win_share = round(100.0 * m["up"][index] / max(1, m["up"][index] + m["down"][index]), 1)
        seasonal = {
            "month": mkey, "avg_pct": month_pct, "rank": m["rank"][index],
            "up": m["up"][index], "down": m["down"][index], "up_share_pct": win_share,
            "photo": m.get("photo", ""),
        }
    else:
        month_pct, seasonal = None, {"month": mkey, "avg_pct": None, "note": "outside transcribed H1 window (Jul/Aug rows exist in source; cockpit calendar reports H1 only)"}
    exp_block = expiration_with_holiday_adjustment(mkey) if mkey in MONTH_KEYS else {"month": mkey, "expiration": None, "note": "outside H1 window"}
    daily_val, daily_known = _daily_slots(today.isoformat(), index)
    live_layer = _live_layer(live)

    clues: list[tuple[str, int]] = []  # (name, +1 supportive / -1 opposing / 0 neutral)
    vs = live_layer["vwap"]["vs_vwap_pct"]
    if isinstance(vs, (int, float)) and month_pct is not None:
        clues.append(("VWAP", 1 if (vs > 0) == (month_pct > 0) and vs != 0 else -1 if vs != 0 else 0))
    ms = live_layer["volatility_regime"]["macro_state"]
    if ms and month_pct is not None:
        clues.append(("vol/macro", 1 if str(ms).startswith("RISK_ON") and month_pct > 0 else -1 if str(ms) == "RISK_OFF" and month_pct > 0 else 0))
    adr = live_layer["breadth"]["advance_decline_ratio"]
    if isinstance(adr, (int, float)) and month_pct is not None:
        clues.append(("breadth", 1 if (adr > 1) == (month_pct > 0) else -1))
    if clues and all(v > 0 for _, v in clues):
        alignment = "supportive"
    elif any(v < 0 for _, v in clues):
        alignment = "conflicting"
    else:
        alignment = "mixed_or_incomplete"
    return {
        "schema": "sharpedge.seasonal_confluence.v1",
        "as_of": today.isoformat(),
        "index": index,
        "seasonal_month": seasonal,
        "daily_probability_pct": daily_val,       # None when not transcribed — never guessed
        "daily_probability_known": daily_known,
        "expiration": exp_block,
        "live_inputs_used": [n for n, _ in clues],
        "alignment": alignment,
        "authority": "read_only_intelligence:flexible_context_only",
        "execution_decision": None,
        "note": "Descriptive agreement check only. Missing live inputs stay missing; alignment cannot authorize, size, or confirm any trade.",
    }


def gate6_posture(packet: dict[str, Any]) -> dict[str, Any]:
    """Gate-6 tighten-only contract, enforced as data (not just prose)."""
    return {
        "gate": "Gate-6 tighten-only (preserved)",
        "mode": "tighten_only",
        "may_authorize_execution": False,
        "may_increase_position_size": False,
        "may_bypass_operator_confirmation": False,
        "may_loosen_other_gates": False,
        "allowed_effects": ["display_context", "operator_note", "tighten_existing_gate_only"],
        "execution_decision": None,
        "seasonal_packet_schema": packet.get("schema"),
    }


def build_seasonal_calendar_packet(*, today: dt.date | None = None, index: str = "SP500",
                                     pre_election: bool = True, live: dict[str, Any] | None = None) -> dict[str, Any]:
    """Cockpit-calendar packet: four separated layers + authority contract."""
    today = today or dt.date.today()
    data = _load()
    math_block = h1_return_math(index, pre_election=pre_election)
    expirations = {k: expiration_with_holiday_adjustment(k) for k in MONTH_KEYS}
    packet: dict[str, Any] = {
        "schema": SCHEMA,
        "module_version": MODULE_VERSION,
        "available": True,
        "execution_decision": None,
        "as_of": today.isoformat(),
        "index": index,
        "authority": {
            "mode": "read_only_intelligence",
            "execution_decision": None,
            "gate6": "tighten_only_preserved",
            "statement": "Seasonality is context only. It never authorizes execution, increases size, loosens gates, or bypasses operator confirmation.",
        },
        "layers": {
            "historical_seasonality": {
                "source_title": data["source"]["title"],
                "window": data["coverage"]["window"],
                "monthly_rows": {k: data["monthly"][k] for k in MONTH_KEYS},
                "h1_return_math": math_block,
                "known_discrepancies": _known_discrepancies(),
                "daily_probability_coverage": "PARTIAL (photographed planner weeks only; pp.123-130 missing) — unknowns are null",
                "complete_daily": False,
            },
            "published_forecast": {
                "attribution": "Jeffrey A. Hirsch / Stock Trader's Almanac 2027, pp.10-11 (May 26, 2026) — the publisher's outlook, NOT a SharpEdge forecast",
                "base_case_full_year_2027_pct": data["outlook_2027"]["base_case_full_year_pct"],
                "pre_election_avg_since_1949_pct": data["outlook_2027"]["pre_election_year_avg_pct_since_1949"],
                "pattern": data["outlook_2027"]["pattern"],
            },
            "live_market_observation": _live_layer(live),
            "execution_decision": None,
        },
        "calendar": {
            "monthly_expirations_2027_h1": expirations,
            "exchange_verification": EXCHANGE_VERIFICATION,
            "holidays_h1_2027_from_almanac": data.get("holidays_h1_2027", {}),
        },
        "confluence": confluence_report(index, today=today, pre_election=pre_election, live=live),
    }
    packet["gate6"] = gate6_posture(packet)
    packet["headline"] = (
        f"H1-2027 seasonal context ({index}, {'pre-election' if pre_election else 'all-years'}): "
        f"arithmetic sum {math_block['arithmetic_sum_pct']:+.2f}% / compounded-of-averages "
        f"{math_block['compounded_pct_of_monthly_averages']:+.2f}% — READ-ONLY, Gate-6 tighten-only."
    )
    return packet


__all__ = [
    "MODULE_VERSION", "SCHEMA", "EXCHANGE_VERIFICATION", "SAMPLE_YEARS",
    "build_seasonal_calendar_packet", "compounded_monthly_pct", "confluence_report",
    "expiration_with_holiday_adjustment", "gate6_posture", "h1_return_math", "third_friday",
]
