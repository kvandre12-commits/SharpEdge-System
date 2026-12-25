"""Seasonal Intelligence v1.0 — governed, read-only Almanac layer.

Layer contract (kept separate on purpose):
  historical_seasonality : frozen transcribed Almanac tables (frequencies/averages)
  published_forecast     : the Almanac author's 2027 outlook <>15% range<> (NOT our forecast)
  live_market_observation: cockpit analytics supplied by caller (VWAP/vol/OPEX/breadth/...)
  execution_decision     : NEVER produced here. Seasonality may only tighten
                           (Gate-6 tighten-only); it cannot authorize execution,
                           increase size, or bypass operator confirmation.
Unknown daily probabilities are None, never interpolated.
"""
try:  # package import (from seasonal_intelligence.seasonal_h1 import ... pulls this first)
    from .seasonal_h1 import (  # noqa: F401
        MODULE_VERSION,
        build_seasonal_calendar_packet,
        compounded_monthly_pct,
        confluence_report,
        expiration_with_holiday_adjustment,
        gate6_posture,
        h1_return_math,
        third_friday,
    )
except Exception:  # cockpit flat-import style (seasonal_h1 on sys.path)
    from seasonal_h1 import (  # noqa: F401
        MODULE_VERSION,
        build_seasonal_calendar_packet,
        compounded_monthly_pct,
        confluence_report,
        expiration_with_holiday_adjustment,
        gate6_posture,
        h1_return_math,
        third_friday,
    )
