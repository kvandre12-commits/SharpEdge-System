"""QF5 trading-calendar verification.

Independently checks the pack's dated claims (weekday labels, session
existence) against the actual 2026/2027 calendar plus the NYSE holiday
schedule. Holiday dates here are the standard NYSE full-day closures;
they are recorded as calendar facts with their own provenance and are
never inferred from price gaps.
"""
from __future__ import annotations

from datetime import date, timedelta

# NYSE full-day holidays 2026 (standard schedule; observed dates).
NYSE_HOLIDAYS_2026 = {
    "2026-01-01",  # New Year's Day
    "2026-01-19",  # MLK Day
    "2026-02-16",  # Washington's Birthday
    "2026-04-03",  # Good Friday
    "2026-05-25",  # Memorial Day
    "2026-06-19",  # Juneteenth
    "2026-07-03",  # Independence Day (observed; Jul 4 = Saturday)
    "2026-09-07",  # Labor Day
    "2026-11-26",  # Thanksgiving
    "2026-12-25",  # Christmas Day
}
NYSE_HOLIDAYS_2027 = {
    "2027-01-01",  # New Year's Day
    "2027-01-18",  # MLK Day
    "2027-02-15",  # Washington's Birthday
    "2027-03-26",  # Good Friday
    "2027-05-31",  # Memorial Day
    "2027-06-18",  # Juneteenth (observed)
    "2027-07-05",  # Independence Day (observed; Jul 4 = Sunday)
    "2027-09-06",  # Labor Day
    "2027-11-25",  # Thanksgiving
    "2027-12-24",  # Christmas Day (observed; Dec 25 = Saturday)
}
ALL_HOLIDAYS = NYSE_HOLIDAYS_2026 | NYSE_HOLIDAYS_2027

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                 "Saturday", "Sunday"]


def weekday_name(iso: str) -> str:
    return WEEKDAY_NAMES[date.fromisoformat(iso).weekday()]


def is_trading_session(iso: str, holidays: set[str] | None = None) -> bool:
    holidays = ALL_HOLIDAYS if holidays is None else holidays
    d = date.fromisoformat(iso)
    return d.weekday() < 5 and iso not in holidays


def sessions_between(start: str, end: str,
                     holidays: set[str] | None = None) -> list[str]:
    holidays = ALL_HOLIDAYS if holidays is None else holidays
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    out, cur = [], d0
    while cur <= d1:
        s = cur.isoformat()
        if cur.weekday() < 5 and s not in holidays:
            out.append(s)
        cur += timedelta(days=1)
    return out


def claim_check(iso: str, claimed_weekday: str | None = None,
                claimed_session: bool | None = None) -> dict:
    """Verify a dated claim from the source pack. Returns facts, and
    'consistent' flags — contradictions are reported, never smoothed."""
    actual_wd = weekday_name(iso)
    actual_session = is_trading_session(iso)
    out: dict = {
        "date": iso, "actual_weekday": actual_wd,
        "is_trading_session": actual_session,
        "is_holiday": iso in ALL_HOLIDAYS,
        "is_weekend": date.fromisoformat(iso).weekday() >= 5,
    }
    if claimed_weekday:
        out["claimed_weekday"] = claimed_weekday
        out["weekday_consistent"] = (actual_wd == claimed_weekday)
    if claimed_session is not None:
        out["claimed_session"] = claimed_session
        out["session_consistent"] = (actual_session == claimed_session)
    return out


def latest_session_on_or_before(iso: str,
                                holidays: set[str] | None = None) -> str:
    """The governing close for an as_of date (weekends/holidays roll back)."""
    holidays = ALL_HOLIDAYS if holidays is None else holidays
    d = date.fromisoformat(iso)
    while d.weekday() >= 5 or d.isoformat() in holidays:
        d -= timedelta(days=1)
    return d.isoformat()
