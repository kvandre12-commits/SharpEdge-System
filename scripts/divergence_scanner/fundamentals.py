"""Point-in-time fundamentals for the divergence scanner.

Honesty contract (this file exists because of it):
- Quarterly financials are keyed by PERIOD-END date as returned by the
  vendor. A quarter ending 2026-01-31 is NOT knowable on 2026-02-01, so
  availability uses a conservative lag (default 45 days after period end,
  matching typical 10-Q filing deadlines). Using period-end as the
  available date would be lookahead fraud in a trench coat.
- Earnings dates use the actual reported earnings timestamp (vendor
  ``get_earnings_dates``), which is point-in-time safe.
- Analyst actions use their GradeDate timestamps: point-in-time safe.
  This is a *proxy* for consensus revisions (no free vintage consensus
  history exists). It is labeled ``analyst_revision_proxy`` everywhere.
- Insider flow parses only open-market buys/sells from transaction text.
  Grants/awards (price 0, "Stock Award") are excluded -- a grant is not
  accumulation.
- Institutional 13F accumulation is NOT implemented: yfinance exposures
  are current-snapshot holders without usable vintage history. Snapshot
  accumulation signals backtested today would be lookahead. Deferred to a
  PIT 13F ingest (see methodology doc). FINRA ATS dark volume exists for
  SPY/WMT only in our DB; the scanner surfaces it when present but never
  requires it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Mapping, Sequence

# Conservative availability lag after quarter end (10-Q: 40d large acc / 45d;
# 10-K: 60/90d). 45d is the honest middle for quarterly prints.
QUARTER_AVAIL_LAG_DAYS = 45

_REV_KEYS = ("OperatingRevenue", "Total Revenue", "Revenue")
_EPS_KEYS = ("Diluted EPS", "Basic EPS")
_NI_KEYS = ("NetIncomeCommonStockholders", "Net Income", "NetIncome")
_GP_KEYS = ("GrossProfit", "Gross Profit")


def _to_date(x: Any) -> date | None:
    if x is None:
        return None
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    try:
        return datetime.fromisoformat(str(x)[:10]).date()
    except Exception:
        try:
            return datetime.strptime(str(x)[:10], "%Y-%m-%d").date()
        except Exception:
            return None


def availability_date(period_end: date, lag_days: int = QUARTER_AVAIL_LAG_DAYS) -> date:
    return period_end + timedelta(days=lag_days)


@dataclass
class QuarterlyFundamentals:
    symbol: str
    period_end: str
    available_from: str  # period_end + lag: earliest honest as-of date
    revenue: float | None = None
    net_income: float | None = None
    diluted_eps: float | None = None
    gross_profit: float | None = None
    revenue_yoy: float | None = None
    net_income_yoy: float | None = None
    gross_margin: float | None = None
    gross_margin_yoy_pp: float | None = None
    source: str = "yfinance_period_end_plus_lag"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pick(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        if k in row and row[k] is not None:
            try:
                return float(row[k])
            except Exception:
                continue
    return None


def quarterly_trajectory(
    symbol: str,
    quarters: Sequence[Mapping[str, Any]],
    lag_days: int = QUARTER_AVAIL_LAG_DAYS,
) -> list[QuarterlyFundamentals]:
    """Normalise vendor quarterly rows into PIT-safe trajectory records.

    Each input mapping needs a ``period_end`` (YYYY-MM-DD) plus any of the
    vendor income-statement fields. Output is sorted by period end with
    YoY/growth computed vs the same quarter a year earlier (4 quarters
    back) when available.
    """
    rows: list[QuarterlyFundamentals] = []
    for q in quarters:
        pe = _to_date(q.get("period_end"))
        if pe is None:
            continue
        # EDGAR rows carry an explicit filed-date availability; honor it
        # verbatim (no lag guessing). Vendor rows get period_end+lag.
        explicit_avail = _to_date(q.get("available_from"))
        avail = explicit_avail or availability_date(pe, lag_days)
        rev = _pick(q, _REV_KEYS)
        ni = _pick(q, _NI_KEYS)
        gp = _pick(q, _GP_KEYS)
        rows.append(
            QuarterlyFundamentals(
                symbol=symbol,
                period_end=pe.isoformat(),
                available_from=avail.isoformat(),
                revenue=rev,
                net_income=ni,
                diluted_eps=_pick(q, _EPS_KEYS),
                gross_profit=gp,
                gross_margin=(gp / rev) if (gp is not None and rev and rev > 0) else None,
                source=str(q.get("source") or "yfinance_period_end_plus_lag"),
            )
        )
    rows.sort(key=lambda r: r.period_end)
    for i, r in enumerate(rows):
        if i >= 4:
            prior = rows[i - 4]
            if prior.revenue and r.revenue is not None:
                r.revenue_yoy = r.revenue / prior.revenue - 1.0
            if prior.net_income and r.net_income is not None and prior.net_income != 0:
                # Guard sign flips: YoY % on negative bases is meaningless.
                r.net_income_yoy = (
                    r.net_income / prior.net_income - 1.0
                    if prior.net_income > 0 and r.net_income > 0
                    else None
                )
            if (
                prior.gross_margin is not None
                and r.gross_margin is not None
            ):
                r.gross_margin_yoy_pp = r.gross_margin - prior.gross_margin
    return rows


def latest_known(trajectory: Sequence[QuarterlyFundamentals], as_of: date) -> QuarterlyFundamentals | None:
    """Most recent quarter honestly knowable on ``as_of`` (available_from <= as_of)."""
    known = [q for q in trajectory if _to_date(q.available_from) is not None and _to_date(q.available_from) <= as_of]  # type: ignore[operator]
    return known[-1] if known else None


@dataclass
class EarningsPrint:
    symbol: str
    earnings_date: str
    reported_eps: float | None
    eps_estimate: float | None
    surprise_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def surprise_streak(
    prints: Sequence[EarningsPrint], as_of: date, lookback: int = 4
) -> dict[str, Any]:
    """Beat/miss streak using only prints on/before ``as_of``. PIT-safe."""
    known = [p for p in prints if (_to_date(p.earnings_date) or date.max) <= as_of]
    known.sort(key=lambda p: p.earnings_date)
    recent = known[-lookback:]
    surprises = [p.surprise_pct for p in recent if p.surprise_pct is not None]
    beats = sum(1 for s in surprises if s > 0)
    misses = sum(1 for s in surprises if s < 0)
    streak = 0
    for p in reversed(known):
        if p.surprise_pct is None:
            break
        if p.surprise_pct > 0:
            if streak >= 0:
                streak += 1
            else:
                break
        elif p.surprise_pct < 0:
            if streak <= 0:
                streak -= 1
            else:
                break
        else:
            break
    return {
        "prints_seen": len(known),
        "recent_beats": beats,
        "recent_misses": misses,
        "recent_surprises_pct": surprises,
        "beat_streak": streak,   # +n = n straight beats, -n = n straight misses
        "mean_surprise_recent_pct": (sum(surprises) / len(surprises)) if surprises else None,
    }


@dataclass
class AnalystAction:
    symbol: str
    action_date: str
    firm: str
    action: str            # vendor Action: up/down/main/up... keep raw
    to_grade: str
    from_grade: str
    price_target_action: str
    current_pt: float | None
    prior_pt: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyst_revision_proxy(
    actions: Sequence[AnalystAction], as_of: date, window_days: int = 90
) -> dict[str, Any]:
    """PROXY for consensus revisions from timestamped analyst actions.

    Scores only information knowable by ``as_of``:
    - upgrades/downgrades (Action up/down),
    - price-target raises/cuts (current vs prior PT on the same action),
    - reiterations are counted as attention, not direction.
    ``net_score`` > 0 is net positive revision pressure. This is NOT a
    vintage consensus EPS revision series; no free source provides one.
    """
    lo = as_of - timedelta(days=window_days)
    known = [
        a for a in actions
        if (_to_date(a.action_date) or date.min) <= as_of
        and (_to_date(a.action_date) or date.min) >= lo
    ]
    upgrades = sum(1 for a in known if str(a.action).lower() == "up")
    downgrades = sum(1 for a in known if str(a.action).lower() == "down")
    pt_raises = sum(
        1 for a in known
        if a.current_pt is not None and a.prior_pt is not None and a.current_pt > a.prior_pt
    )
    pt_cuts = sum(
        1 for a in known
        if a.current_pt is not None and a.prior_pt is not None and a.current_pt < a.prior_pt
    )
    pt_moves = [
        a.current_pt / a.prior_pt - 1.0
        for a in known
        if a.current_pt is not None and a.prior_pt and a.prior_pt > 0
    ]
    return {
        "window_days": window_days,
        "actions_seen": len(known),
        "upgrades": upgrades,
        "downgrades": downgrades,
        "pt_raises": pt_raises,
        "pt_cuts": pt_cuts,
        "mean_pt_change_pct": (sum(pt_moves) / len(pt_moves)) if pt_moves else None,
        "net_score": (upgrades - downgrades) + (pt_raises - pt_cuts),
        "label": "analyst_action_proxy_not_consensus_vintage",
    }


@dataclass
class InsiderFlow:
    symbol: str
    txn_date: str
    insider: str
    position: str
    kind: str              # "buy" | "sell" | "other"
    shares: float
    value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_insider_text(text: str) -> str:
    t = str(text).lower()
    if t.startswith("sale") or "sale at price" in t or "sale at" in t:
        return "sell"
    if "purchase" in t or t.startswith("buy"):
        return "buy"
    # Grants, awards, exercises, conversions, gifts: not open-market flow.
    return "other"


def parse_insider_transactions(
    symbol: str, rows: Sequence[Mapping[str, Any]]
) -> list[InsiderFlow]:
    """Parse vendor insider rows; keep only open-market buys/sells as flow."""
    out: list[InsiderFlow] = []
    for r in rows:
        d = _to_date(r.get("Start Date") or r.get("date") or r.get("txn_date"))
        if d is None:
            continue
        kind = _classify_insider_text(str(r.get("Text", "")))
        try:
            shares = abs(float(r.get("Shares") or 0.0))
        except Exception:
            shares = 0.0
        try:
            value = abs(float(r.get("Value") or 0.0))
        except Exception:
            value = 0.0
        out.append(
            InsiderFlow(
                symbol=symbol,
                txn_date=d.isoformat(),
                insider=str(r.get("Insider", "")),
                position=str(r.get("Position", "")),
                kind=kind,
                shares=shares,
                value=value,
            )
        )
    out.sort(key=lambda x: x.txn_date)
    return out


def insider_net_buying(
    flows: Sequence[InsiderFlow], as_of: date, window_days: int = 90
) -> dict[str, Any]:
    """Net open-market insider buying knowable by ``as_of`` (PIT-safe)."""
    lo = as_of - timedelta(days=window_days)
    known = [
        f for f in flows
        if lo <= (_to_date(f.txn_date) or date.min) <= as_of
    ]
    buys = [f for f in known if f.kind == "buy"]
    sells = [f for f in known if f.kind == "sell"]
    buy_val = sum(f.value for f in buys)
    sell_val = sum(f.value for f in sells)
    return {
        "window_days": window_days,
        "open_market_buys": len(buys),
        "open_market_sells": len(sells),
        "buy_value": buy_val,
        "sell_value": sell_val,
        "net_value": buy_val - sell_val,
        "distinct_buyers": len({f.insider for f in buys}),
        "net_buying": buy_val > sell_val and len(buys) > 0,
    }


@dataclass
class FundamentalSnapshot:
    """Everything knowable about a name's business as of one date."""

    symbol: str
    as_of: str
    latest_quarter: QuarterlyFundamentals | None = None
    surprise: dict[str, Any] = field(default_factory=dict)
    analyst_proxy: dict[str, Any] = field(default_factory=dict)
    insider: dict[str, Any] = field(default_factory=dict)
    available: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "as_of": self.as_of,
            "latest_quarter": self.latest_quarter.to_dict() if self.latest_quarter else None,
            "surprise": self.surprise,
            "analyst_proxy": self.analyst_proxy,
            "insider": self.insider,
            "available": self.available,
            "notes": self.notes,
        }

    @property
    def revenue_yoy(self) -> float | None:
        return self.latest_quarter.revenue_yoy if self.latest_quarter else None

    @property
    def net_income_yoy(self) -> float | None:
        return self.latest_quarter.net_income_yoy if self.latest_quarter else None

    @property
    def gross_margin_yoy_pp(self) -> float | None:
        return self.latest_quarter.gross_margin_yoy_pp if self.latest_quarter else None

    @property
    def beat_streak(self) -> int:
        return int(self.surprise.get("beat_streak", 0) or 0)

    @property
    def analyst_net_score(self) -> float:
        return float(self.analyst_proxy.get("net_score", 0) or 0)

    @property
    def insider_net_buying_flag(self) -> bool:
        return bool(self.insider.get("net_buying", False))


def build_snapshot(
    symbol: str,
    as_of: date,
    trajectory: Sequence[QuarterlyFundamentals],
    prints: Sequence[EarningsPrint],
    actions: Sequence[AnalystAction],
    insider_flows: Sequence[InsiderFlow],
) -> FundamentalSnapshot:
    lat = latest_known(trajectory, as_of)
    notes: list[str] = []
    if lat is None:
        notes.append("no_quarter_knowable_yet")
    snap = FundamentalSnapshot(
        symbol=symbol,
        as_of=as_of.isoformat(),
        latest_quarter=lat,
        surprise=surprise_streak(prints, as_of),
        analyst_proxy=analyst_revision_proxy(actions, as_of),
        insider=insider_net_buying(insider_flows, as_of),
        available=lat is not None,
        notes=notes,
    )
    return snap


def peer_relative_strength(
    symbol_rs_slope: float | None,
    peer_slopes: Sequence[float | None],
) -> float | None:
    """Rank (0..1) of this name's RS slope within its peer set.

    Returns percentile of ``symbol_rs_slope`` among peers (1.0 = strongest).
    None when peers are unavailable -- sector rotation cannot be judged
    without peers, and we refuse to guess.
    """
    peers = sorted(s for s in peer_slopes if s is not None)
    if symbol_rs_slope is None or len(peers) < 2:
        return None
    below = sum(1 for s in peers if s <= symbol_rs_slope)
    return below / len(peers)
