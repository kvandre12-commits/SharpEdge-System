from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))
sys.path.insert(0, str(ROOT / "cockpit" / "seasonal_intelligence"))

from seasonal_h1 import (  # noqa: E402
    build_seasonal_calendar_packet,
    compounded_monthly_pct,
    confluence_report,
    expiration_with_holiday_adjustment,
    gate6_posture,
    h1_return_math,
)


def test_arithmetic_vs_compounded_separated_and_labelled():
    m = h1_return_math("SP500", pre_election=True)
    assert m["arithmetic_sum_pct"] == 12.1
    # compounded differs from the naive sum — that difference is the point
    assert m["compounded_pct_of_monthly_averages"] != m["arithmetic_sum_pct"]
    assert m["compounded_pct_of_monthly_averages"] == compounded_monthly_pct(m["monthly_pct"])
    assert "NOT a compounded return" in m["arithmetic_note"]
    ndx = h1_return_math("NASDAQ", pre_election=True)
    assert ndx["arithmetic_sum_pct"] == 20.4


def test_layers_separated_and_no_execution_decision():
    pkt = build_seasonal_calendar_packet(today=dt.date(2027, 4, 15), index="SP500",
                                         live={"vs_vwap_pct": 0.31, "macro_state": "RISK_ON_CALM"})
    layers = pkt["layers"]
    assert set(layers) == {"historical_seasonality", "published_forecast", "live_market_observation", "execution_decision"}
    assert layers["execution_decision"] is None
    assert pkt["authority"]["execution_decision"] is None
    assert layers["published_forecast"]["base_case_full_year_2027_pct"] == [12, 16]
    assert "NOT a SharpEdge forecast" in layers["published_forecast"]["attribution"]
    assert layers["historical_seasonality"]["complete_daily"] is False
    assert layers["historical_seasonality"]["known_discrepancies"]  # Jan R2000 preserved


def test_gate6_tighten_only_never_authorizes():
    pkt = build_seasonal_calendar_packet(today=dt.date(2027, 1, 15))
    g6 = pkt["gate6"]
    assert g6["mode"] == "tighten_only"
    assert g6["may_authorize_execution"] is False
    assert g6["may_increase_position_size"] is False
    assert g6["may_bypass_operator_confirmation"] is False
    assert g6["may_loosen_other_gates"] is False
    assert g6["execution_decision"] is None
    assert gate6_posture(pkt)["may_authorize_execution"] is False


def test_unknown_daily_probability_stays_null():
    known = confluence_report("SP500", today=dt.date(2027, 2, 1))
    assert known["daily_probability_known"] is True and known["daily_probability_pct"] == 76.2
    unknown = confluence_report("SP500", today=dt.date(2027, 2, 2))
    assert unknown["daily_probability_known"] is False
    assert unknown["daily_probability_pct"] is None
    # Russell indices have no D/S/N mapping in source -> always None
    russ = confluence_report("R2000", today=dt.date(2027, 2, 1))
    assert russ["daily_probability_pct"] is None


def test_june_holiday_adjusted_expiration_pending_official():
    june = expiration_with_holiday_adjustment("2027-06")
    assert june["third_friday"] == "2027-06-18"
    assert june["expiration"] == "2027-06-17"
    assert june["weekday"] == "Thursday" and june["holiday_adjusted"] is True
    assert june["official_verification"] == "pending_official"
    jan = expiration_with_holiday_adjustment("2027-01")
    assert jan["expiration"] == "2027-01-15" and jan["holiday_adjusted"] is False


def test_confluence_descriptive_only():
    sup = confluence_report("SP500", today=dt.date(2027, 4, 15),
                            live={"vs_vwap_pct": 0.2, "macro_state": "RISK_ON_CALM", "advance_decline_ratio": 1.4})
    assert sup["alignment"] == "supportive" and sup["execution_decision"] is None
    con = confluence_report("SP500", today=dt.date(2027, 4, 15), live={"vs_vwap_pct": -0.3})
    assert con["alignment"] == "conflicting"
    empty = confluence_report("SP500", today=dt.date(2027, 4, 15), live=None)
    assert empty["alignment"] == "mixed_or_incomplete" and empty["live_inputs_used"] == []


def test_frozen_data_hash_stable():
    import hashlib

    frozen = ROOT / "cockpit" / "seasonal_intelligence" / "almanac_2027_h1_v1_frozen.json"
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() == \
        "3934bb9a9af4dbfd15d3d82af5894350a70050e45b07c8ec0a7ea7c5ddc5f916"
