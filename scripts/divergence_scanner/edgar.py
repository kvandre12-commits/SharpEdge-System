"""SEC EDGAR quarterly fundamentals (PIT-exact via filing dates).

Why EDGAR: yfinance quarterly statements return only ~5 quarters, which
starves YoY growth (needs quarter-4). EDGAR companyconcept gives full
history with a `filed` date per value -- availability is the filing date,
point-in-time exact, no lag guessing.

Honesty notes:
- Values use the FIRST filing for each period end (restatements ignored;
  availability = first filed date). Documented v1 simplification.
- 10-Q values are often year-to-date cumulative. Discrete quarters are
  derived by subtraction within a fiscal year; where derivation is
  impossible the value is None, never interpolated.
- Free endpoint, declared UA, ~1 req/concept. Cached by fetch.py.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from .fundamentals import QuarterlyFundamentals

UA = "SharpEdgeResearch/1.0 research@example.com"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CONCEPT_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}"
    "/us-gaap/{concept}.json"
)
CACHE_DIR = Path("data/divergence_cache")

REVENUE_CONCEPTS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "Revenues",  # NVDA's modern tag; concept choice = most rows wins (below)
)
NET_INCOME_CONCEPTS = (
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
)
GROSS_PROFIT_CONCEPTS = ("GrossProfit",)
EPS_DILUTED_CONCEPTS = ("EarningsPerShareDiluted",)


def _get_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (SEC https)
        raw = resp.read()
    try:
        import gzip

        raw = gzip.decompress(raw)
    except Exception:
        pass
    return json.loads(raw)


def cik_for_symbol(symbol: str, cache: bool = True) -> int | None:
    cache_file = CACHE_DIR / "_sec_ticker_cik.json"
    mapping: dict[str, int] = {}
    if cache and cache_file.exists():
        try:
            mapping = json.loads(cache_file.read_text())
        except Exception:
            mapping = {}
    if symbol.upper() not in mapping:
        try:
            raw = _get_json(TICKERS_URL)
            mapping = {
                str(v["ticker"]).upper(): int(v["cik_str"]) for v in raw.values()
            }
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(mapping))
        except Exception:
            return mapping.get(symbol.upper())
    return mapping.get(symbol.upper())


def _to_date(x: Any) -> date | None:
    if x is None:
        return None
    try:
        return datetime.fromisoformat(str(x)[:10]).date()
    except Exception:
        return None


def fetch_concept_rows(cik: int, concept: str, unit: str = "USD") -> list[dict[str, Any]]:
    """All USD rows for one concept: end/start/val/filed/fp/form."""
    try:
        payload = _get_json(CONCEPT_URL.format(cik=cik, concept=concept))
    except Exception:
        return []
    rows = (payload.get("units") or {}).get(unit) or []
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("form") not in ("10-Q", "10-K"):
            continue
        end = _to_date(r.get("end"))
        filed = _to_date(r.get("filed"))
        if end is None or filed is None:
            continue
        try:
            val = float(r["val"])
        except Exception:
            continue
        out.append(
            {
                "start": _to_date(r.get("start")),
                "end": end,
                "val": val,
                "filed": filed,
                "fp": str(r.get("fp") or ""),
            }
        )
    return out


def _first_filed_by_end(rows: list[dict[str, Any]]) -> dict[date, dict[str, Any]]:
    by_end: dict[date, dict[str, Any]] = {}
    for r in sorted(rows, key=lambda x: x["filed"]):
        by_end.setdefault(r["end"], r)  # earliest filing wins (PIT v1)
    return by_end


def discrete_quarters(
    rows: list[dict[str, Any]],
) -> dict[date, tuple[float, date]]:
    """Derive discrete single-quarter values keyed by period end.

    Returns {period_end: (value, available_from)} where available_from is
    the filing date of the (possibly cumulative) source row. Cumulative
    YTD rows are de-cumulated against the prior cumulative row sharing
    the same fiscal-year start; underivable quarters are omitted.
    """
    by_end = _first_filed_by_end(rows)
    ordered = [by_end[k] for k in sorted(by_end)]
    result: dict[date, tuple[float, date]] = {}
    for r in ordered:
        start, end, val, filed = r["start"], r["end"], r["val"], r["filed"]
        if start is None:
            # No duration info: trust fp Q1/FY-less rows only if short group.
            continue
        span = (end - start).days
        if span <= 100:
            result[end] = (val, filed)
            continue
        # Cumulative: subtract the longest earlier cumulative sharing start.
        prior = None
        for p in ordered:
            if p["end"] < end and p["start"] == start and p["end"] != end:
                if prior is None or p["end"] > prior["end"]:
                    prior = p
        if prior is not None:
            result[end] = (val - prior["val"], filed)
        # else: cannot de-cumulate honestly -> omit (None upstream).
    return result


def _best_concept_series(
    cik: int, concepts: tuple[str, ...], unit: str = "USD"
) -> dict[date, tuple[float, date]]:
    """Pick the concept with the most discrete quarters (tag migration
    means NVDA's early years live under one tag, recent years under
    another; first-match would starve YoY). Honest merge: if the best
    concept still lacks history another covers, gaps stay None."""
    best: dict[date, tuple[float, date]] = {}
    for concept in concepts:
        rows = fetch_concept_rows(cik, concept, unit)
        if not rows:
            continue
        series = discrete_quarters(rows)
        if len(series) > len(best):
            best = series
    return best


def fetch_edgar_quarterly(symbol: str) -> list[QuarterlyFundamentals]:
    """Full PIT quarterly trajectory for revenue/NI/gross profit/EPS."""
    cik = cik_for_symbol(symbol)
    if cik is None:
        return []
    rev = _best_concept_series(cik, REVENUE_CONCEPTS)
    ni = _best_concept_series(cik, NET_INCOME_CONCEPTS)
    gp = _best_concept_series(cik, GROSS_PROFIT_CONCEPTS)
    eps = _best_concept_series(cik, EPS_DILUTED_CONCEPTS, unit="USD/shares")
    if not rev and not ni:
        return []

    ends = sorted(set(rev) | set(ni) | set(gp))
    out: list[QuarterlyFundamentals] = []
    # Reuse trajectory YoY logic via quarterly_trajectory-compatible rows:
    # availability = max(filed dates of components present) -- knowable only
    # when the last component filed. Conservative and PIT-safe.
    from .fundamentals import quarterly_trajectory

    rows_in: list[dict[str, Any]] = []
    for end in ends:
        comps = [s.get(end) for s in (rev, ni, gp) if end in s]
        eps_c = eps.get(end)
        if eps_c:
            comps.append(eps_c)
        if not comps:
            continue
        avail = max(c[1] for c in comps)  # type: ignore[index]
        rows_in.append(
            {
                "period_end": end.isoformat(),
                "available_from": avail.isoformat(),
                "OperatingRevenue": rev[end][0] if end in rev else None,
                "NetIncomeCommonStockholders": ni[end][0] if end in ni else None,
                "GrossProfit": gp[end][0] if end in gp else None,
                "Diluted EPS": eps[end][0] if end in eps else None,
            }
        )
    traj = quarterly_trajectory(symbol, rows_in)
    for q in traj:
        q.source = "sec_edgar_filed_date"
    return traj
