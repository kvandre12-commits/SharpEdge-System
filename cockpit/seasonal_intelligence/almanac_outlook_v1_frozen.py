"""Stock Trader's Almanac 2027 H1 (Jan-Jun) seasonal outlook for SharpEdge.

Data lives in data/almanac_2027_outlook_h1.json, transcribed 2026-12-25 from
Kurtis's photos of the spiral-bound 2027 edition (pp.8-11 outlook, pp.12-13
strategy calendar, monthly Vital Statistics pp.14/24/32/40/48/58).

SCOPE / HONESTY RULES
- This is historical seasonal frequency data, NOT a forecast and NOT advice.
- Monthly rows are complete for Jan-Jun (plus Jul/Aug, photographed too).
- Daily D/S/N probabilities are PARTIAL (only photographed planner weeks).
  `complete` stays False until pp.123-130 grids are photographed/transcribed.
- 2027 is a pre-election year: the `pre_election_avg_pct` row is the one the
  Almanac itself steers H1-2027 readers to.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "almanac_2027_outlook_h1.json"
INDICES = ("DJIA", "SP500", "NASDAQ", "R1000", "R2000")
MONTH_KEYS = ("2027-01", "2027-02", "2027-03", "2027-04", "2027-05", "2027-06")

_cache: dict[str, Any] | None = None


def load_almanac() -> dict[str, Any]:
    global _cache
    if _cache is None:
        _cache = json.loads(DATA_PATH.read_text())
    return _cache


def monthly_row(month: str, index: str = "SP500") -> dict[str, Any]:
    """One index in one month: {rank, up, down, avg_pct, pre_election_avg_pct, ...}"""
    if index not in INDICES:
        raise ValueError(f"index must be one of {INDICES}, got {index!r}")
    m = load_almanac()["monthly"][month]  # KeyError with month if unknown
    return {
        "month": month,
        "index": index,
        "rank": m["rank"][index],
        "up": m["up"][index],
        "down": m["down"][index],
        "avg_pct": m["avg_pct"][index],
        "pre_election_avg_pct": m["pre_election_avg_pct"][index],
        "photo": m.get("photo", ""),
    }


def h1_outlook(index: str = "SP500", *, pre_election: bool = True) -> dict[str, Any]:
    """Six-month (Jan-Jun 2027) seasonal summary for one index.

    Sums the pre-election-year monthly averages (default, since 2027 is a
    pre-election year) or the all-years averages. A sum of monthly averages
    is an approximation of H1 drift, labelled as such — never a target.
    """
    field = "pre_election_avg_pct" if pre_election else "avg_pct"
    months = [monthly_row(k, index) for k in MONTH_KEYS]
    total = round(sum(m[field] for m in months), 2)
    best = max(months, key=lambda m: m[field])
    worst = min(months, key=lambda m: m[field])
    return {
        "schema": "sharpedge.almanac_h1_outlook.v1",
        "index": index,
        "basis": "pre_election_year" if pre_election else "all_years",
        "months": months,
        "h1_sum_pct_approx": total,
        "best_month": {"month": best["month"], "pct": best[field]},
        "worst_month": {"month": worst["month"], "pct": worst[field]},
        "complete_daily": False,
        "note": "Sum of monthly seasonal averages (approx). Historical frequencies, not a forecast.",
    }


def expiration_date(month: str) -> str:
    """2027 monthly options expiration (3rd Friday) from Strategy Calendar."""
    return load_almanac()["monthly_expiration_2027_h1"][month]


def daily_probability(date_iso: str) -> dict[str, Any] | None:
    """Transcribed D/S/N for a date if photographed, else None (never guess)."""
    for row in load_almanac()["daily_probabilities"]["examples_transcribed"]:
        if row.get("date") == date_iso:
            return dict(row)
    return None


def validate() -> list[str]:
    """Sanity checks; returns problem strings ([] == clean)."""
    data = load_almanac()
    problems: list[str] = []
    for key in MONTH_KEYS:
        m = data["monthly"][key]
        for idx in INDICES:
            for field in ("rank", "up", "down", "avg_pct", "pre_election_avg_pct"):
                if idx not in m[field]:
                    problems.append(f"{key} missing {field}.{idx}")
            # Footer sample sizes: Dow&S&P 1950-May2026=77, NASDAQ 1971-=56,
            # Russells 1979-=48. May/Jun/Aug legitimately read sample-1
            # (partial May 2026). Only flag sums ABOVE sample (misprints).
            sample = {"DJIA": 77, "SP500": 77, "NASDAQ": 56, "R1000": 48, "R2000": 48}[idx]
            total = m["up"][idx] + m["down"][idx]
            if total > sample:
                problems.append(f"{key} {idx} up+down={total} exceeds sample {sample} (flagged in JSON uncertain)")
    for key, iso in data["monthly_expiration_2027_h1"].items():
        if key in MONTH_KEYS and not iso.startswith(key):
            problems.append(f"expiration {key} -> {iso} mismatch")
    return problems


__all__ = [
    "INDICES", "MONTH_KEYS", "load_almanac", "monthly_row",
    "h1_outlook", "expiration_date", "daily_probability", "validate",
]
