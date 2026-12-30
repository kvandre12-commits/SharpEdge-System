#!/usr/bin/env python3
"""Attack friction DIRECTLY: couple alpha<->friction by STRUCTURE. MODEL, not fills.

Why this exists
---------------
``oos_options_expectancy.py`` sweeps ``alpha`` (leverage) and ``friction`` as two
INDEPENDENT free knobs. That quietly lets you pretend you can buy a cheap,
high-alpha OTM vertical AND pay low friction at the same time. You cannot. On a
real chain the two are coupled through the DEBIT:

* A cheap OTM 1-wide vertical has a tiny debit, so a fixed bid/ask crossing is a
  BIG fraction of that debit  -> high alpha, HIGH friction%.
* A wide / near-money vertical, or a single long put, costs much more, so the
  same bid/ask is a SMALL fraction of the debit -> lower alpha, LOW friction%.

So the honest question is not "what friction can we tolerate?" but "does any
achievable STRUCTURE on these liquid names land friction below its OWN breakeven
friction (= alpha * mean signal R)?" This script answers that for the binding
(train) window, where the whole executability problem lives.

Discipline (same as its siblings)
---------------------------------
* Executable P&L uses the SIGNAL's raw r_multiple, never the excess-over-baseline.
* Structures are STATED presets for liquid large-caps, not tuned to green. Friction
  is DERIVED arithmetic (legs * half_spread / debit), so the alpha<->friction
  coupling is baked in, not assumed away.
* Two bid/ask regimes are swept (tight patient-limit vs typical) so nothing rides
  on one flattering fill assumption.
* Net expectancy is averaged over the REAL cohort R distribution, not a point.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from oos_harness import LOCKED_BOUNDARY  # noqa: E402
from oos_options_expectancy import spread_pnl_on_debit  # noqa: E402
from oos_regime_baseline import DEFAULT_ATR_WIN, load_daily_ohlc, select_window  # noqa: E402
from oos_vol_normalized import (  # noqa: E402
    attach_r_multiple,
    compute_pre_entry_atr,
    load_trades_with_entry,
)

# Half-spread CONCEDED per leg vs mid, in $ of option premium. "tight" = patient
# limit on a very liquid chain; "typical" = pay closer to the touch.
BIDASK_REGIMES = {"tight": 0.02, "typical": 0.05}

# CONFIRMED by backtest_same_day_breakouts.py: entry on the intraday breakout,
# exit at the SAME session close (or stop). So the hold is INTRADAY -- a fraction
# of one trading session, never overnight. We sweep that fraction. 1.0 = held the
# whole session (worst case); 0.25 = a late-session breakout.
HOLD_FRACTIONS = (0.25, 0.5, 1.0)

# ATM theta is vol-INDEPENDENT as a fraction of premium: premium ~ sqrt(T), so the
# per-DAY decay fraction is ~ 1/(2*DTE). The lever is the DTE you actually buy.
def theta_per_day(dte: int) -> float:
    return 1.0 / (2.0 * dte)


@dataclass(frozen=True)
class Structure:
    """A stated option structure for a liquid large-cap weekly. debit/width in $."""

    name: str
    legs: int          # bid/ask crossings on entry (2 = vertical, 1 = single leg)
    debit: float       # premium paid, $ per contract
    alpha: float       # return-on-debit per +1.0R favorable underlying move
    width: float       # strike width, $ (verticals); 0 => single leg, uncapped-ish
    dte: int           # days-to-expiry bought; drives theta via ~1/(2*DTE)
    theta_retention: float  # fraction of gross theta the structure actually EATS.
                       # ~1.0 for a naked long put; ~0.2 for a vertical whose short
                       # leg finances most of the decay. This is where verticals
                       # fight back on the theta gate.

    @property
    def cap_mult(self) -> float:
        """Payoff ceiling as a multiple of debit."""
        if self.width <= 0:  # single long option: no structural cap, bound loosely
            return 5.0
        return max(0.0, (self.width - self.debit) / self.debit)

    def friction(self, half_spread: float) -> float:
        """Round-trip cost as a FRACTION OF DEBIT (derived, coupled to debit)."""
        return (self.legs * half_spread) / self.debit

    @property
    def theta_day(self) -> float:
        """Net decay as FRACTION OF DEBIT per full session, derived from DTE."""
        return theta_per_day(self.dte) * self.theta_retention

    def decay(self, hold_fraction: float) -> float:
        """Theta/vega bleed as a FRACTION OF DEBIT over an intraday hold."""
        return self.theta_day * hold_fraction


# Concrete menu, cheapest/most-levered -> widest/least-levered, plus a single put.
# dte=5 (weekly) => gross theta ~10%/day; verticals retain ~20% of it (short leg
# finances the rest), the naked put eats ~100%. Stated, not tuned.
STRUCTURES = (
    Structure("OTM 1-wide vertical",      legs=2, debit=0.30, alpha=4.0, width=1.0, dte=5, theta_retention=0.2),
    Structure("near-money 2-wide vertical", legs=2, debit=0.95, alpha=3.0, width=2.0, dte=5, theta_retention=0.2),
    Structure("wide 5-wide vertical",     legs=2, debit=2.60, alpha=2.0, width=5.0, dte=5, theta_retention=0.2),
    Structure("single ATM long put",      legs=1, debit=3.20, alpha=2.5, width=0.0, dte=5, theta_retention=1.0),
)


def net_expectancy(
    rs: list[float], struct: Structure, cost: float
) -> dict[str, float]:
    """``cost`` = friction + decay, both as fractions of debit, subtracted up front."""
    nets = [
        spread_pnl_on_debit(r, struct.alpha, struct.cap_mult) - cost for r in rs
    ]
    return {
        "mean_net": sum(nets) / len(nets),
        "winrate": sum(1 for x in nets if x > 0) / len(nets),
    }


def load_cohort_r(args: argparse.Namespace) -> tuple[list[float], list[str]]:
    trades = select_window(
        load_trades_with_entry(args.trades), args.boundary, args.window
    )
    if args.side != "both":
        trades = [t for t in trades if t["side"] == args.side]
    symbols = sorted({t.get("symbol", "") for t in trades if t.get("symbol")})
    atr_maps = {
        s: compute_pre_entry_atr(b, args.win)
        for s, b in load_daily_ohlc(args.db, symbols).items()
    }
    norm, _ = attach_r_multiple(trades, atr_maps)
    return [t["r_multiple"] for t in norm], symbols


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trades", default="outputs/breakout_backtest_trades_pooled.csv")
    ap.add_argument("--db", default="data/spy_truth.db")
    ap.add_argument("--boundary", default=LOCKED_BOUNDARY)
    ap.add_argument("--window", default="train", choices=["oos", "train", "all"])
    ap.add_argument("--side", default="short", choices=["short", "long", "both"])
    ap.add_argument("--win", type=int, default=DEFAULT_ATR_WIN)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    rs, symbols = load_cohort_r(args)
    mean_r = sum(rs) / len(rs)

    print(f"window: {args.window}   side: {args.side}   symbols: {', '.join(symbols)}")
    print(f"cohort: {len(rs)} trades   mean SIGNAL R (collected): {mean_r:+.4f}R")
    print("\nStructures: alpha<->friction COUPLED through debit. net = clip(alpha*R,"
          " -1, cap) - friction, averaged over the real R distribution.\n")

    # Friction-only view (entry cost, no hold) at the typical bid/ask.
    hs = BIDASK_REGIMES["typical"]
    print(f"[1] FRICTION ONLY (typical bid/ask, no hold)  alpha<->friction coupled:")
    print(f"  {'structure':<26}{'alpha':>6}{'debit':>7}{'fric%':>7}{'net%':>8}")
    for s in STRUCTURES:
        f = s.friction(hs)
        res = net_expectancy(rs, s, f)
        flag = "+" if res["mean_net"] > 0 else "-"
        print(f"  {s.name:<26}{s.alpha:>5.0f}x{s.debit:>7.2f}{f*100:>6.1f}%"
              f"{flag}{res['mean_net']*100:>6.1f}%")

    # Theta/vega gate: friction + decay over a swept INTRADAY hold fraction. Hold is
    # same-session by strategy definition, so decay is a FRACTION of one day's theta.
    print(f"\n[2] THETA/VEGA GATE (dte=5, same-session hold): net% after friction(typical) + decay:")
    head = f"  {'structure':<26}{'theta/d':>8}" + "".join(
        f"{('hold'+str(h)):>9}" for h in HOLD_FRACTIONS
    )
    print(head)
    for s in STRUCTURES:
        f = s.friction(hs)
        row = f"  {s.name:<26}{s.theta_day*100:>6.1f}%"
        for h in HOLD_FRACTIONS:
            res = net_expectancy(rs, s, f + s.decay(h))
            flag = "+" if res["mean_net"] > 0 else "-"
            row += f"{flag}{res['mean_net']*100:>7.1f}%"
        print(row)

    print("\nRead: [1] shows the double-friction + payoff-cap drag; [2] adds theta/vega")
    print("bleed over the SAME-SESSION hold (fraction of one day; decay ~ 1/(2*DTE)).")
    print("A structure is executable only if it stays POSITIVE after BOTH. Verticals are")
    print("~theta-neutral; the naked put trades that for no payoff cap + single-leg")
    print("friction. MODEL, not fills; theta is vol-independent ATM. Stated, not tuned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
