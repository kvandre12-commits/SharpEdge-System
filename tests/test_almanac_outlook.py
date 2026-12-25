from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))

from almanac_outlook import (
    INDICES,
    MONTH_KEYS,
    daily_probability,
    expiration_date,
    h1_outlook,
    monthly_row,
    validate,
)


def test_dataset_validates_clean():
    # Exactly one known flag: Jan R2000 up+down (58) exceeds its 48yr sample
    # in the printed table itself. Anything else appearing = regression.
    problems = validate()
    assert len(problems) == 1 and "2027-01 R2000" in problems[0]


def test_h1_months_complete_for_all_indices():
    data_months = [monthly_row(k, "SP500")["month"] for k in MONTH_KEYS]
    assert data_months == ["2027-01", "2027-02", "2027-03", "2027-04", "2027-05", "2027-06"]
    for idx in INDICES:
        for key in MONTH_KEYS:
            row = monthly_row(key, idx)
            assert row["up"] > 0 and row["down"] >= 0 and 1 <= row["rank"] <= 12


def test_pre_election_h1_sums_match_transcribed_tables():
    # SP500 pre-election: 4.2 + 1.0 + 1.9 + 3.4 - 0.1 + 1.7 = 12.1
    spx = h1_outlook("SP500")
    assert spx["h1_sum_pct_approx"] == 12.1
    assert spx["best_month"] == {"month": "2027-01", "pct": 4.2}
    assert spx["worst_month"] == {"month": "2027-05", "pct": -0.1}
    # NASDAQ pre-election strength is the Almanac's H1 story: 7.1+2.5+3.3+3.3+1.5+2.7
    ndx = h1_outlook("NASDAQ")
    assert ndx["h1_sum_pct_approx"] == 20.4
    assert ndx["complete_daily"] is False


def test_all_years_basis_differs_and_april_leads_spx():
    spx = h1_outlook("SP500", pre_election=False)
    assert spx["basis"] == "all_years"
    assert spx["best_month"]["month"] == "2027-04"  # #2 month all-years


def test_expiration_dates_are_third_fridays_in_month():
    import datetime as dt

    assert expiration_date("2027-01") == "2027-01-15"
    # June 2027: 3rd Friday (Jun 18) is Juneteenth-observed market holiday,
    # so the Almanac circles Thu Jun 17 instead (verified in zoomed crop
    # of p.12, 2026-12-25). Encode the book, don't "correct" it.
    assert expiration_date("2027-06") == "2027-06-17"
    for key in MONTH_KEYS:
        d = dt.date.fromisoformat(expiration_date(key))
        assert d.month == int(key[-2:])
        if key == "2027-06":
            assert d.weekday() == 3  # Thursday exception, see above
        else:
            assert d.weekday() == 4  # Friday


def test_daily_probability_never_guesses():
    row = daily_probability("2027-02-01")
    assert row is not None and row["S"] == 76.2
    assert daily_probability("2027-02-02") is None  # photographed? no -> None


def test_unknown_index_rejected():
    try:
        monthly_row("2027-01", "FTSE")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown index")
