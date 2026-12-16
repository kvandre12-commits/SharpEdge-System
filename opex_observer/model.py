"""Pure, research-only calculations for the Structural Expiry Observer.

This module has no execution or webhook imports.  Its GEX values are explicitly
model estimates, not observations of dealer inventory.
"""

from __future__ import annotations

import calendar
import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "sharpedge.opex_observer.v1.2"
ESTIMATOR_VERSION = "opex-gex-proxy-v1"
SIGN_CONVENTION = "sum(call_gamma*call_oi)-sum(put_gamma*put_oi)"
PRIMARY_OUTCOME = "absolute_close_distance_from_frozen_pin_bps"
CANONICAL_OBSERVATION_TIME_ET = "09:45"
# A scheduler can wake a second or two early/late; the canonical freeze is a
# bounded window around 09:45:00 ET, not an exact wall-clock minute. This is a
# timing-boundary fix only and does not alter any estimator or outcome math.
CANONICAL_WINDOW_SECONDS = 90
NY = ZoneInfo("America/New_York")


def canonical_eligibility(
    observed_et: dt.datetime,
    *,
    window_seconds: int = CANONICAL_WINDOW_SECONDS,
) -> tuple[bool, float]:
    """Return (eligible, seconds_from_canonical) for the 09:45 ET freeze window."""
    target = observed_et.replace(hour=9, minute=45, second=0, microsecond=0)
    seconds_from = abs((observed_et - target).total_seconds())
    return seconds_from <= window_seconds, seconds_from


class ObservationError(ValueError):
    """Raised when an observation would violate the preregistered contract."""


@dataclass(frozen=True)
class ObservationClock:
    observed_at: dt.datetime
    oi_source_session: dt.date
    received_at: dt.datetime

    def validate(self) -> None:
        if self.observed_at.tzinfo is None or self.received_at.tzinfo is None:
            raise ObservationError("observation and receipt timestamps must be timezone-aware")
        observation_session = self.observed_at.astimezone(NY).date()
        if self.oi_source_session >= observation_session:
            raise ObservationError(
                "OI source session must precede the observation session; "
                "same-session OI would leak future close information"
            )


def third_friday(year: int, month: int) -> dt.date:
    month_calendar = calendar.monthcalendar(year, month)
    fridays = [week[calendar.FRIDAY] for week in month_calendar if week[calendar.FRIDAY]]
    return dt.date(year, month, fridays[2])


def next_monthly_opex(on_date: dt.date) -> dt.date:
    candidate = third_friday(on_date.year, on_date.month)
    if candidate >= on_date:
        return candidate
    if on_date.month == 12:
        return third_friday(on_date.year + 1, 1)
    return third_friday(on_date.year, on_date.month + 1)


def _number(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _leg_exposure(leg: Mapping[str, Any]) -> float:
    return _number(leg.get("gamma")) * _number(leg.get("open_interest"))


def _expiry_profile(chain: Mapping[float, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    signed = 0.0
    gross = 0.0
    call_component = 0.0
    put_component = 0.0
    strike_rows: list[dict[str, float]] = []
    for strike in sorted(chain):
        legs = chain[strike]
        call_value = _leg_exposure(legs.get("C", {}))
        put_value = _leg_exposure(legs.get("P", {}))
        strike_gross = call_value + put_value
        call_component += call_value
        put_component += put_value
        signed += call_value - put_value
        gross += strike_gross
        strike_rows.append(
            {
                "strike": float(strike),
                "call_gamma_oi": call_value,
                "put_gamma_oi": put_value,
                "gross_gamma_oi": strike_gross,
            }
        )
    candidate_pin = max(strike_rows, key=lambda row: row["gross_gamma_oi"], default=None)
    informative = sum(row["gross_gamma_oi"] > 0 for row in strike_rows)
    return {
        "signed_gamma_oi_proxy": signed if informative else None,
        "gross_gamma_oi_proxy": gross if informative else None,
        "call_component": call_component if informative else None,
        "put_component": put_component if informative else None,
        "candidate_pin": candidate_pin["strike"] if candidate_pin and informative else None,
        "informative_strike_count": informative,
        "strike_count": len(strike_rows),
        "by_strike": strike_rows,
    }


def build_observation(
    *,
    symbol: str,
    spot: float,
    book: Mapping[dt.date, Mapping[float, Mapping[str, Mapping[str, Any]]]],
    clock: ObservationClock,
    source: Mapping[str, Any],
    raw_sha256: str,
    later_window_days: int = 35,
) -> dict[str, Any]:
    """Build a frozen observation while enforcing point-in-time OI validity."""
    clock.validate()
    if spot <= 0:
        raise ObservationError("spot must be positive")

    observed_et = clock.observed_at.astimezone(NY)
    observation_session = observed_et.date()
    canonical_time, seconds_from_canonical = canonical_eligibility(observed_et)
    expiry = next_monthly_opex(observation_session)
    expiring = _expiry_profile(book.get(expiry, {}))
    later_profiles = []
    later_cutoff = expiry + dt.timedelta(days=later_window_days)
    for later_expiry in sorted(book):
        if expiry < later_expiry <= later_cutoff:
            later_profiles.append((later_expiry, _expiry_profile(book[later_expiry])))

    later_gross_values = [
        profile["gross_gamma_oi_proxy"]
        for _, profile in later_profiles
        if profile["gross_gamma_oi_proxy"] is not None
    ]
    later_gross = sum(later_gross_values) if later_gross_values else None
    expiring_gross = expiring["gross_gamma_oi_proxy"]
    denominator = (expiring_gross or 0.0) + (later_gross or 0.0)
    share = expiring_gross / denominator if expiring_gross is not None and denominator else None
    pin = expiring["candidate_pin"]

    quality_warnings = [
        "Open interest identifies contracts, not dealer direction.",
        "GEX is an assumption-dependent proxy, not observed dealer inventory.",
        "OI source session precedes this observation by contract.",
        "Rolls are not disappearances and require longitudinal evidence.",
        "Macro calendar status is unverified in observer v1.",
    ]
    if not expiring["informative_strike_count"]:
        quality_warnings.append("Expiring chain has no informative gamma/OI points.")

    return {
        "schema": SCHEMA,
        "authority": "none",
        "research_only": True,
        "can_activate_trade": False,
        "symbol": symbol.upper(),
        "observation": {
            "observed_at": clock.observed_at.isoformat(),
            "observation_session": observation_session.isoformat(),
            "received_at": clock.received_at.isoformat(),
            "oi_source_session": clock.oi_source_session.isoformat(),
            "oi_lag_enforced": True,
            "canonical_time_et": CANONICAL_OBSERVATION_TIME_ET,
            "canonical_window_seconds": CANONICAL_WINDOW_SECONDS,
            "seconds_from_canonical": round(seconds_from_canonical, 3),
            "primary_study_eligible": canonical_time,
            "eligibility_reason": (
                f"within_canonical_window_pm{CANONICAL_WINDOW_SECONDS}s"
                if canonical_time
                else "outside_canonical_window"
            ),
        },
        "expiration": {
            "date": expiry.isoformat(),
            "type": "quarterly" if expiry.month in {3, 6, 9, 12} else "monthly",
            "calendar_days_to_expiry": (expiry - observation_session).days,
            "later_window_days": later_window_days,
        },
        "market": {"spot": spot},
        "estimator": {
            "version": ESTIMATOR_VERSION,
            "sign_convention": SIGN_CONVENTION,
            "sign_interpretation": "proxy_only_not_observed_dealer_direction",
            "frozen_before_outcome": True,
        },
        "exposure": {
            "expiring": expiring,
            "later_expiries": [
                {
                    "expiration": later_expiry.isoformat(),
                    "gross_gamma_oi_proxy": profile["gross_gamma_oi_proxy"],
                }
                for later_expiry, profile in later_profiles
            ],
            "later_window_gross_gamma_oi_proxy": later_gross,
            "expiring_share_of_window_gross": share,
            "candidate_pin": pin,
            "spot_distance_from_pin_bps": (
                abs(spot - pin) / spot * 10_000 if pin is not None else None
            ),
        },
        "primary_outcome": {
            "name": PRIMARY_OUTCOME,
            "status": "pending",
            "official_close": None,
            "value_bps": None,
        },
        "source": {**dict(source), "raw_sha256": raw_sha256},
        "quality_warnings": quality_warnings,
    }


def grade_primary_outcome(observation: Mapping[str, Any], official_close: float) -> dict[str, Any]:
    """Grade only the preregistered primary outcome against the frozen pin."""
    if official_close <= 0:
        raise ObservationError("official close must be positive")
    if not observation.get("observation", {}).get("primary_study_eligible", False):
        raise ObservationError("noncanonical observation cannot enter the primary study")
    pin = observation.get("exposure", {}).get("candidate_pin")
    if pin is None:
        raise ObservationError("observation has no frozen candidate pin")
    spot = _number(observation.get("market", {}).get("spot"))
    if spot <= 0:
        raise ObservationError("observation has no valid frozen spot")
    graded = dict(observation)
    graded["primary_outcome"] = {
        "name": PRIMARY_OUTCOME,
        "status": "graded",
        "official_close": official_close,
        "value_bps": abs(official_close - float(pin)) / spot * 10_000,
    }
    return graded
