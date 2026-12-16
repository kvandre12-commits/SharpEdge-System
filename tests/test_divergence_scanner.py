"""Unit tests for the divergence scanner's pure core.

These freeze the PIT contract: a quarter must not be knowable before
period_end+45d, an earnings print must not count before its date, a
deteriorating business must never classify as a candidate, and price
features at T must not peek past T.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from divergence_scanner.detectors import compute_price_features  # noqa: E402
from divergence_scanner.fundamentals import (  # noqa: E402
    AnalystAction,
    EarningsPrint,
    InsiderFlow,
    build_snapshot,
    parse_insider_transactions,
    quarterly_trajectory,
)
from divergence_scanner.taxonomy import classify  # noqa: E402


def _bars(n=300, start=100.0, drift=-0.1, vol=1_000_000):
    bars = []
    px = start
    d0 = date(2025, 1, 1)
    for i in range(n):
        px = max(1.0, px + drift)
        bars.append(
            {
                "date": (d0 + timedelta(days=i)).isoformat(),
                "open": px,
                "high": px * 1.01,
                "low": px * 0.99,
                "close": px,
                "volume": float(vol),
            }
        )
    return bars


def _healthy_quarters():
    rows = []
    # 8 quarters ending 2024-03-31 .. 2025-12-31, revenue growing 10% YoY.
    ends = [date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31),
            date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31)]
    base = 100.0
    for i, e in enumerate(ends):
        rev = base * (1.10 ** (i // 4)) * (1 + 0.01 * (i % 4))
        rows.append({
            "period_end": e.isoformat(),
            "OperatingRevenue": rev,
            "NetIncomeCommonStockholders": rev * 0.2 * (1.05 ** (i // 4)),
            "GrossProfit": rev * 0.40,
        })
    return quarterly_trajectory("TEST", rows)


def test_quarter_not_knowable_before_lag():
    traj = _healthy_quarters()
    # Quarter ending 2025-12-31 available_from = +45d = 2026-02-14.
    early = build_snapshot("TEST", date(2026, 1, 15), traj, [], [], [])
    assert early.latest_quarter is not None
    assert early.latest_quarter.period_end == "2025-09-30"  # not the Dec quarter
    on_time = build_snapshot("TEST", date(2026, 2, 20), traj, [], [], [])
    assert on_time.latest_quarter.period_end == "2025-12-31"


def test_price_features_no_lookahead():
    bars = _bars(300)
    full = compute_price_features("TEST", bars)
    sliced = compute_price_features("TEST", bars[:280])
    assert full is not None and sliced is not None
    assert sliced.as_of == bars[279]["date"]
    assert sliced.close == bars[279]["close"]


def test_deteriorating_business_vetoed_from_candidate():
    traj = _healthy_quarters()
    # Corrupt the latest YoY: revenue AND income collapse vs year-ago
    # quarter (a single-factor dip is "unknown" by design; multi-factor
    # deterioration is the decline veto this test exists to freeze).
    for q in traj:
        if q.period_end == "2025-12-31":
            q.revenue = traj[4].revenue * 0.5
            q.revenue_yoy = -0.5
            q.net_income_yoy = -0.5
            q.gross_margin_yoy_pp = -0.03
    bars = _bars(300)  # falling tape -> near lows / drawdown
    feats = compute_price_features("TEST", bars)
    assert feats is not None
    snap = build_snapshot("TEST", date(2026, 3, 1), traj, [], [], [])
    cls = classify(feats, snap)
    assert cls.taxonomy == "structural_decline"
    assert not cls.is_candidate


def test_healthy_near_low_is_candidate():
    traj = _healthy_quarters()
    bars = _bars(300)
    feats = compute_price_features("TEST", bars)
    assert feats is not None
    snap = build_snapshot("TEST", date(2026, 3, 1), traj, [], [], [])
    cls = classify(feats, snap)
    assert cls.taxonomy == "temporary_distress"
    assert cls.is_candidate


def test_insider_grants_are_not_buying():
    rows = [
        {"Start Date": "2026-01-05", "Text": "Stock Award(Grant) at price 0.00 per share.",
         "Insider": "A", "Position": "Officer", "Shares": 1000, "Value": 0},
        {"Start Date": "2026-01-06", "Text": "Purchase at price 50.00 per share.",
         "Insider": "B", "Position": "Director", "Shares": 100, "Value": 5000},
    ]
    flows = parse_insider_transactions("TEST", rows)
    assert [f.kind for f in flows] == ["other", "buy"]


def test_surprise_streak_pit():
    prints = [
        EarningsPrint("TEST", "2025-02-01", 1.1, 1.0, 10.0),
        EarningsPrint("TEST", "2025-05-01", 1.2, 1.0, 20.0),
        EarningsPrint("TEST", "2026-02-01", 0.5, 1.0, -50.0),  # future miss
    ]
    traj = _healthy_quarters()
    snap_early = build_snapshot("TEST", date(2025, 8, 1), traj, prints, [], [])
    assert snap_early.beat_streak == 2  # future miss invisible
    snap_late = build_snapshot("TEST", date(2026, 3, 1), traj, prints, [], [])
    assert snap_late.beat_streak == -1


def test_analyst_proxy_pit():
    actions = [
        AnalystAction("TEST", "2025-01-10", "Firm", "up", "Buy", "Hold", "Raises", 120.0, 100.0),
        AnalystAction("TEST", "2026-02-10", "Firm", "down", "Hold", "Buy", "Lowers", 80.0, 120.0),
    ]
    traj = _healthy_quarters()
    early = build_snapshot("TEST", date(2025, 3, 1), traj, [], actions, [])
    assert early.analyst_net_score > 0
    late = build_snapshot("TEST", date(2026, 3, 1), traj, [], actions, [])
    # 90d window at 2026-03-01 sees only the downgrade.
    assert late.analyst_net_score < 0
