"""Taxonomy classifier: which animal is this new low?

Kurtis's four-way split, made mechanical:
- TEMPORARY_DISTRESS: healthy business (improving/stable fundamentals),
  price near lows. The interesting bucket.
- SECTOR_ROTATION: the peer group is falling together; this name is not
  special -- RS vs peers is middling and peers are in drawdown too.
- STRUCTURAL_DECLINE: fundamentals deteriorating (negative revenue/NI
  growth, margin compression, miss streak, downgrades). Falling knife.
  Excluded by design.
- CAPITULATION: heavy selling climax (volume climax + drawdown) that may
  exhaust remaining sellers. A *texture* overlay, not a business judgment:
  it can ride on top of distress, but also on structural decline (dead-cat
  risk), so it never overrides a decline verdict.

Labels are ordered and mutually exclusive except capitulation_overlay,
which is reported separately so the backtest can test interactions
honestly instead of letting one score smear everything together.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .detectors import PriceFeatures
from .fundamentals import FundamentalSnapshot

Taxonomy = Literal[
    "temporary_distress",
    "sector_rotation",
    "structural_decline",
    "capitulation",
    "unclassified",
    "insufficient_data",
]

TAXONOMIES = (
    "temporary_distress",
    "sector_rotation",
    "structural_decline",
    "capitulation",
    "unclassified",
    "insufficient_data",
)


@dataclass
class Classification:
    symbol: str
    as_of: str
    taxonomy: Taxonomy
    capitulation_overlay: bool
    divergence_score: float | None   # higher = price down + business up
    is_candidate: bool               # temporary_distress & near lows
    reasons: list[str] = field(default_factory=list)
    vetoes: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fundamental_health(
    snap: FundamentalSnapshot | None, reasons: list[str], vetoes: list[str]
) -> tuple[str, float]:
    """Return (healthy|deteriorating|unknown, health_score).

    Health score components (each knowable at as_of):
    revenue_yoy, net_income_yoy, gross_margin_yoy_pp, beat streak,
    analyst proxy net score, insider net buying.
    """
    if snap is None or not snap.available:
        return "unknown", 0.0
    q = snap.latest_quarter
    score = 0.0
    points = 0
    neg_points = 0

    def tilt(cond_pos: bool, cond_neg: bool, weight: float, label: str) -> None:
        nonlocal score, points, neg_points
        if cond_pos:
            score += weight
            points += 1
            reasons.append(f"fund:+{label}")
        elif cond_neg:
            score -= weight
            neg_points += 1
            reasons.append(f"fund:-{label}")
            vetoes.append(f"deteriorating:{label}")

    if q is not None:
        if q.revenue_yoy is not None:
            tilt(q.revenue_yoy > 0.02, q.revenue_yoy < -0.02, 1.0, "revenue_yoy")
        if q.net_income_yoy is not None:
            tilt(q.net_income_yoy > 0.05, q.net_income_yoy < -0.05, 1.0, "net_income_yoy")
        if q.gross_margin_yoy_pp is not None:
            tilt(q.gross_margin_yoy_pp > 0.005, q.gross_margin_yoy_pp < -0.005, 0.5, "gross_margin")
    tilt(snap.beat_streak >= 1, snap.beat_streak <= -1, 0.75, "earnings_beats")
    tilt(
        snap.analyst_net_score >= 1,
        snap.analyst_net_score <= -2,
        0.75,
        "analyst_proxy",
    )
    if snap.insider_net_buying_flag:
        score += 0.5
        reasons.append("fund:+insider_net_buying")

    if neg_points >= 2 and score < 0:
        return "deteriorating", score
    if points >= 1 and score > 0:
        return "healthy", score
    if score < -0.5:
        return "deteriorating", score
    return "unknown", score


def classify(
    price: PriceFeatures,
    snap: FundamentalSnapshot | None,
    peer_rs_percentile: float | None = None,
    peer_drawdown_median: float | None = None,
    presets: dict[str, Any] | None = None,
) -> Classification:
    """Classify one (price, fundamentals) pair. Pure; no fetching.

    ``peer_drawdown_median`` is the median peer drawdown-from-52w-high
    (negative). Sector rotation needs BOTH: peers broadly down AND this
    name not distinguishably stronger than peers.
    """
    p = presets or {}
    near_low_pct = float(p.get("near_low_pct", 0.10))
    dd_alert = float(p.get("drawdown_alert_pct", 0.25))

    reasons: list[str] = []
    vetoes: list[str] = []
    evidence: dict[str, Any] = {
        "pct_above_52w_low": price.pct_above_52w_low,
        "drawdown_52w": price.drawdown_52w,
        "rs_slope_21d": price.rs_slope_21d,
        "rs_slope_63d": price.rs_slope_63d,
        "rs_63d": price.rs_63d,
        "vol_climax_5d": price.vol_climax_5d,
        "vol_climax_mult_5d": price.vol_climax_mult_5d,
        "peer_rs_percentile": peer_rs_percentile,
        "peer_drawdown_median": peer_drawdown_median,
    }
    if snap is not None:
        evidence.update(
            {
                "revenue_yoy": snap.revenue_yoy,
                "net_income_yoy": snap.net_income_yoy,
                "gross_margin_yoy_pp": snap.gross_margin_yoy_pp,
                "beat_streak": snap.beat_streak,
                "analyst_net_score": snap.analyst_net_score,
                "insider_net_buying": snap.insider_net_buying_flag,
                "latest_quarter_period": (
                    snap.latest_quarter.period_end if snap.latest_quarter else None
                ),
            }
        )

    near_low = (
        price.pct_above_52w_low is not None
        and price.pct_above_52w_low <= near_low_pct
    )
    in_drawdown = (
        price.drawdown_52w is not None and price.drawdown_52w <= -dd_alert
    )
    capitulation = bool(price.vol_climax_5d and in_drawdown)
    if capitulation:
        reasons.append("volume_climax_in_drawdown")

    health, health_score = _fundamental_health(snap, reasons, vetoes)
    evidence["fundamental_health"] = health
    evidence["health_score"] = health_score

    # Divergence score: price weakness vs business strength.
    # Price weakness: deeper drawdown + near low + clashing RS.
    # Business strength: health_score. Missing pieces shrink toward 0.
    divergence: float | None = None
    if snap is not None and snap.available:
        price_weak = 0.0
        if price.drawdown_52w is not None:
            price_weak += min(1.0, abs(price.drawdown_52w) / 0.50)
        if near_low:
            price_weak += 0.5
        if price.rs_slope_21d is not None and price.rs_slope_21d < 0:
            price_weak += 0.25
        divergence = round(health_score * (0.5 + price_weak), 4)

    # --- ordered decision (decline veto first: never call a deteriorating
    # business a candidate just because volume spiked) ---
    taxonomy: Taxonomy
    is_candidate = False

    if health == "deteriorating" and (in_drawdown or near_low):
        taxonomy = "structural_decline"
    elif capitulation and health != "deteriorating" and not near_low:
        # Capitulation texture without a near-low print and without a
        # healthy-business read: label the texture, invent no thesis.
        taxonomy = "capitulation"
    elif near_low and health == "healthy":
        taxonomy = "temporary_distress"
        is_candidate = True
    elif (
        peer_rs_percentile is not None
        and peer_drawdown_median is not None
        and peer_drawdown_median <= -dd_alert
        and 0.30 <= peer_rs_percentile <= 0.70
        and in_drawdown
    ):
        taxonomy = "sector_rotation"
        reasons.append("peers_in_drawdown_rs_middling")
    elif not (near_low or in_drawdown):
        taxonomy = "unclassified"
        reasons.append("not_near_low_not_in_drawdown")
    else:
        taxonomy = "unclassified"

    if taxonomy == "structural_decline":
        is_candidate = False
    if capitulation and taxonomy in ("temporary_distress",):
        reasons.append("distress_with_capitulation_overlay")

    return Classification(
        symbol=price.symbol,
        as_of=price.as_of,
        taxonomy=taxonomy,
        capitulation_overlay=capitulation,
        divergence_score=divergence,
        is_candidate=is_candidate,
        reasons=reasons,
        vetoes=vetoes,
        evidence=evidence,
    )
