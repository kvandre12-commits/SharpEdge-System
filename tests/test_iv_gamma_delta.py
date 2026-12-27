"""Gamma (IV30 total-variance + oracle) and Delta (validation/PIT/
session-aligned returns) regression suites."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.qf5 import metrics  # noqa: E402
from cockpit.qf5.iv import (  # noqa: E402
    bs_price, implied_vol_from_price, iv30_blend, iv30_from_chain,
)


# ------------------------------------------------------------------ Gamma

def test_bs_oracle_roundtrip():
    px = bs_price(spot=100, strike=100, t_years=30 / 365, rate=0.0,
                  sigma=0.35, is_call=True)
    rec = implied_vol_from_price(price=px, spot=100, strike=100,
                                 t_years=30 / 365, rate=0.0, is_call=True)
    assert rec is not None and abs(rec - 0.35) < 1e-6


def test_total_variance_interpolation_math():
    # w(T)=sigma^2*T linear: sigma1=0.40@20d, sigma2=0.50@40d
    # w20=3.2, w40=10.0 -> w30=6.6 -> sigma30=sqrt(6.6/30)=0.46904...
    per = [{"expiration": "2027-01-13", "dte": 20, "iv_atm": 0.40},
           {"expiration": "2027-02-02", "dte": 40, "iv_atm": 0.50}]
    out = iv30_blend(per, as_of="2026-12-24")
    assert out["method"].startswith("total_variance")
    assert abs(out["iv30"] - math.sqrt(6.6 / 30)) < 1e-9
    # sigma-blend (the old wrong object) would give 0.45 — must differ
    assert abs(out["iv30"] - 0.45) > 0.01


def test_single_expiry_proxy_honestly_labeled():
    per = [{"expiration": "2027-01-15", "dte": 22, "iv_atm": 0.46}]
    out = iv30_blend(per, as_of="2026-12-24")
    assert "SINGLE_EXPIRY_PROXY" in out["method"]


def test_iv_timestamp_eligibility_excludes_stale():
    chain = {"expiration": "2027-01-29", "source_as_of": "test",
             "calls": [{"contract": "X", "strike": 140.0, "bid": 5.0,
                        "ask": 5.4, "implied_volatility": 0.48,
                        "last_trade": "2026-12-23 15:00:00+00:00",
                        "open_interest": 100}],
             "puts": []}
    out = iv30_from_chain(chain, spot=141.83, as_of="2026-12-24")
    assert out["iv_atm"] is None  # stale print excluded -> missing


# ------------------------------------------------------------------ Delta

def test_clean_rows_rejects_nonfinite_zero_duplicate():
    rows = [{"session_date": "2026-12-24", "close": 100.0},
            {"session_date": "2026-12-24", "close": 101.0},
            {"session_date": "2026-12-25", "close": float("nan")},
            {"session_date": "2026-12-28", "close": float("inf")},
            {"session_date": "2026-12-29", "close": 0.0},
            {"session_date": "2026-12-30", "close": 105.0}]
    cr = metrics.clean_rows(rows, as_of="2026-12-31")
    assert cr["closes"] == [("2026-12-24", 100.0), ("2026-12-30", 105.0)]
    assert cr["rejected"] == 3 and cr["duplicates"] == 1


def test_published_at_pit_exclusion():
    rows = [{"session_date": "2026-12-24", "close": 100.0,
             "published_at": "2027-01-05"}]
    assert metrics.clean_rows(rows, as_of="2026-12-27")["closes"] == []


def test_gap_spanning_return_is_not_daily():
    rows = [{"session_date": "2026-12-24", "close": 100.0},
            {"session_date": "2026-12-28", "close": 110.0},
            {"session_date": "2026-12-30", "close": 121.0}]
    rets = metrics.log_returns_by_date(rows, as_of="2026-12-31")
    # Thu->Mon valid (Fri holiday + weekend); Mon->Wed skips Tue: excluded
    assert set(rets) == {"2026-12-28"}


def test_zero_width_range_no_div0():
    rows = [{"session_date": "2026-12-24", "open": 100, "high": 100,
             "low": 100, "close": 100, "volume": 1},
            {"session_date": "2026-12-28", "open": 100, "high": 100,
             "low": 100, "close": 100, "volume": 1}]
    r = metrics.rolling_range_52w(rows, as_of="2026-12-31")
    assert r["pct_of_range"] is None
