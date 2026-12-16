"""SharpEdge divergence scanner: new lows, improving business.

Pure detectors + taxonomy classifier. No network, no DB writes here --
fetching lives in ../scan_new_lows_divergence.py, backtesting in
../backtest_new_lows_divergence.py.

Core research question (Kurtis): among names approaching new lows, which
have improving (not deteriorating) fundamentals? Price decline alone is
four different animals -- temporary distress, sector rotation, structural
decline, capitulation -- and only the first/last can be interesting.
"""

from .detectors import (
    PRESETS,
    PriceFeatures,
    compute_price_features,
    pct_from_52w_low,
    rs_vs_benchmark,
)
from .fundamentals import (
    AnalystAction,
    EarningsPrint,
    FundamentalSnapshot,
    InsiderFlow,
    QuarterlyFundamentals,
    analyst_revision_proxy,
    insider_net_buying,
    parse_insider_transactions,
    peer_relative_strength,
    quarterly_trajectory,
    surprise_streak,
)
from .taxonomy import (
    TAXONOMIES,
    Taxonomy,
    classify,
)

__all__ = [
    "PRESETS",
    "PriceFeatures",
    "compute_price_features",
    "pct_from_52w_low",
    "rs_vs_benchmark",
    "AnalystAction",
    "EarningsPrint",
    "FundamentalSnapshot",
    "InsiderFlow",
    "QuarterlyFundamentals",
    "analyst_revision_proxy",
    "insider_net_buying",
    "parse_insider_transactions",
    "peer_relative_strength",
    "quarterly_trajectory",
    "surprise_streak",
    "TAXONOMIES",
    "Taxonomy",
    "classify",
]
