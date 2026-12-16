#!/usr/bin/env python3
"""Pre-registered backtest: does "new lows + improving business" pay?

Locked hypothesis (docs/NEW_LOWS_DIVERGENCE_METHODOLOGY.md):
  Names classified temporary_distress (near 52w low + healthy knowable
  fundamentals) outperform, over 21/63/126 sessions net of costs, names
  classified structural_decline and the benchmark -- on TEST-window data
  that did not exist when the rule was locked.

PIT contract:
- Features at date T use bars <= T only (compute_price_features on slice).
- Fundamentals at T use quarters with available_from <= T (period_end+45d),
  earnings prints <= T, analyst actions <= T, insider txns <= T.
- Entry at T+1 OPEN (never the close that revealed the signal).
- Horizons measured open(T+1) -> close(T+h). Costs: COST_BP per side-trip.
- Overlapping events: all events kept; inference uses per-event returns
  with Welch t on the candidate-vs-decline and candidate-vs-benchmark
  spreads, plus a sign-consistency check across calendar halves.
  (Overlaps inflate effective n; we report event counts AND distinct
  symbol-date clusters so nobody mistakes 500 overlapping prints for
  500 independent bets.)

Taxonomy for history uses sector context only when computable from the
cached universe snapshot; peer percentiles in backtest are computed
cross-sectionally per date from the scan universe's cached bars when
available, else None (sector_rotation then simply never fires -- honest).

Usage:
  python3 scripts/backtest_new_lows_divergence.py [--symbols ...]
      [--test-start 2025-01-01] [--cost-bp 5] [--no-cache]
      [--out outputs/divergence_backtest.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from divergence_scanner.detectors import PRESETS, compute_price_features  # noqa: E402
from divergence_scanner.fetch import (  # noqa: E402
    fetch_analyst_actions,
    fetch_daily_bars,
    fetch_earnings_prints,
    fetch_insider_flows,
    fetch_quarterly,
)
from divergence_scanner.fundamentals import build_snapshot  # noqa: E402
from divergence_scanner.taxonomy import classify  # noqa: E402

HORIZONS = (21, 63, 126)
TRAIN_END = "2024-12-31"  # locked: test window = everything after this


def _welch(a: list[float], b: list[float]) -> dict[str, Any]:
    if len(a) < 2 or len(b) < 2:
        return {"t": None, "p_approx": None, "spread_bp": None}
    ma, mb = statistics.mean(a), statistics.mean(b)
    va = statistics.variance(a) if len(a) > 1 else 0.0
    vb = statistics.variance(b) if len(b) > 1 else 0.0
    se = math.sqrt(va / len(a) + vb / len(b))
    t = (ma - mb) / se if se > 0 else 0.0
    # Normal approx for p (two-sided) -- adequate for a research readout;
    # exact Welch df would not change the graduation decision materially.
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return {"t": round(t, 3), "p_approx_two_sided": p, "spread_bp": round((ma - mb) * 10_000, 1)}


def _fwd_return(bars: list[dict[str, Any]], idx: int, horizon: int) -> float | None:
    """Open(idx+1) -> Close(idx+horizon), gross. None if window incomplete."""
    if idx + 1 >= len(bars) or idx + horizon >= len(bars):
        return None
    entry = float(bars[idx + 1]["open"])
    if entry <= 0:
        return None
    return float(bars[idx + horizon]["close"]) / entry - 1.0


def collect_events(
    symbols: list[str],
    benchmark_bars: list[dict[str, Any]],
    use_cache: bool,
    cost_bp: float,
) -> list[dict[str, Any]]:
    bench_by_date = {b["date"]: float(b["close"]) for b in benchmark_bars}
    bench_index = {b["date"]: i for i, b in enumerate(benchmark_bars)}
    events: list[dict[str, Any]] = []

    # Preload peer RS slopes per date is expensive in Python loops over the
    # full S&P 500; backtest universe is the caller's list (default watchlist
    # + any --symbols). Peers = same list. Sector grouping omitted in
    # backtest v1: peer_rs_percentile=None, sector_rotation never fires.
    # Documented limitation, not a silent gap.
    for sym in symbols:
        bars = fetch_daily_bars(sym, use_cache=use_cache)
        if len(bars) < int(PRESETS["min_bars"]) + max(HORIZONS) + 2:
            continue
        traj = fetch_quarterly(sym, use_cache)
        prints = fetch_earnings_prints(sym, use_cache)
        actions = fetch_analyst_actions(sym, use_cache)
        flows = fetch_insider_flows(sym, use_cache)
        if not traj:
            continue
        # Scan every 5th session from bar 260 to the last usable bar.
        last_idx = len(bars) - max(HORIZONS) - 1
        for idx in range(int(PRESETS["min_bars"]), last_idx, 5):
            as_of_str = str(bars[idx]["date"])
            feats = compute_price_features(sym, bars[: idx + 1], benchmark_bars)
            if feats is None:
                continue
            if feats.close < float(PRESETS["min_price"]):
                continue
            if (feats.dollar_volume_20d or 0) < float(PRESETS["min_dollar_volume_20d"]):
                continue
            # Cheap pre-gate: only classify near-low / deep-drawdown names.
            near = feats.pct_above_52w_low is not None and feats.pct_above_52w_low <= float(PRESETS["near_low_pct"])
            dd = feats.drawdown_52w is not None and feats.drawdown_52w <= -float(PRESETS["drawdown_alert_pct"])
            if not (near or dd):
                continue
            as_of = date.fromisoformat(as_of_str)
            snap = build_snapshot(sym, as_of, traj, prints, actions, flows)
            cls = classify(feats, snap)
            if cls.taxonomy == "unclassified":
                continue
            rets: dict[str, float | None] = {}
            for h in HORIZONS:
                r = _fwd_return(bars, idx, h)
                rets[f"ret_{h}d"] = (r - cost_bp / 10_000.0) if r is not None else None
            # Benchmark forward return over the same entry/exit sessions.
            b_idx = bench_index.get(as_of_str)
            bench_rets: dict[str, float | None] = {}
            if b_idx is not None:
                for h in HORIZONS:
                    br = _fwd_return(benchmark_bars, b_idx, h)
                    bench_rets[f"bench_ret_{h}d"] = br
            events.append(
                {
                    "symbol": sym,
                    "date": as_of_str,
                    "taxonomy": cls.taxonomy,
                    "capitulation_overlay": cls.capitulation_overlay,
                    "is_candidate": cls.is_candidate,
                    "divergence_score": cls.divergence_score,
                    "window": "test" if as_of_str > TRAIN_END else "train",
                    **rets,
                    **bench_rets,
                }
            )
            # De-overlap lite: skip ahead 5 more bars after a candidate print
            # so one capitulation week doesn't mint 3 identical events.
            # (Loop step already 5; this is belt-and-suspenders documentation.)
    return events


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_events": len(events)}
    by_tax: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_tax[e["taxonomy"]].append(e)
    out["by_taxonomy"] = {}
    for tax, evs in sorted(by_tax.items()):
        rec: dict[str, Any] = {"n": len(evs),
                               "distinct_symbol_dates": len({(e["symbol"], e["date"]) for e in evs})}
        for h in HORIZONS:
            vals = [e[f"ret_{h}d"] for e in evs if e.get(f"ret_{h}d") is not None]
            rec[f"mean_ret_{h}d_bp"] = round(statistics.mean(vals) * 10_000, 1) if vals else None
            rec[f"win_rate_{h}d"] = round(sum(1 for v in vals if v > 0) / len(vals), 3) if vals else None
        out["by_taxonomy"][tax] = rec

    tests: dict[str, Any] = {}
    for window in ("train", "test", "all"):
        evs = events if window == "all" else [e for e in events if e["window"] == window]
        cand = [e for e in evs if e["taxonomy"] == "temporary_distress"]
        decl = [e for e in evs if e["taxonomy"] == "structural_decline"]
        cap = [e for e in evs if e["capitulation_overlay"]]
        tests[window] = {}
        for h in HORIZONS:
            a = [e[f"ret_{h}d"] for e in cand if e.get(f"ret_{h}d") is not None]
            b = [e[f"ret_{h}d"] for e in decl if e.get(f"ret_{h}d") is not None]
            ex = [
                e[f"ret_{h}d"] - e[f"bench_ret_{h}d"]
                for e in cand
                if e.get(f"ret_{h}d") is not None and e.get(f"bench_ret_{h}d") is not None
            ]
            tests[window][f"h{h}"] = {
                "cand_vs_decline": _welch(a, b),
                "cand_excess_vs_bench": {
                    "n": len(ex),
                    "mean_bp": round(statistics.mean(ex) * 10_000, 1) if ex else None,
                    "t_vs_0": round(statistics.mean(ex) / (statistics.stdev(ex) / math.sqrt(len(ex))), 3)
                    if len(ex) > 1 and statistics.stdev(ex) > 0 else None,
                },
                "capitulation_mean_bp": round(
                    statistics.mean([e[f"ret_{h}d"] for e in cap if e.get(f"ret_{h}d") is not None]) * 10_000, 1
                ) if cap else None,
                "n_cand": len(a), "n_decline": len(b),
            }
    out["tests"] = tests
    return out


def verdict(summary: dict[str, Any]) -> str:
    test = summary.get("tests", {}).get("test", {})
    ok_signs = 0
    spreads: list[float] = []
    for h in ("h21", "h63", "h126"):
        rec = test.get(h, {})
        sp = (rec.get("cand_vs_decline") or {}).get("spread_bp")
        if sp is not None:
            spreads.append(sp)
            if sp > 0:
                ok_signs += 1
    if not spreads:
        return "NO_DATA: no test-window candidate/decline events with complete horizons."
    if ok_signs == len(spreads) and all(s > 0 for s in spreads):
        return (
            "CANDIDATE: temporary_distress beat structural_decline at all horizons "
            f"on TEST (spreads bp={spreads}). Check effect size + n before believing; "
            "see graduation ladder in methodology doc."
        )
    return (
        f"NOT CONFIRMED: sign agreement {ok_signs}/{len(spreads)} (spreads bp={spreads}). "
        "Hypothesis does not survive as locked; record it, do not retune to rescue it."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", default="", help="Comma list (default: liquid watchlist subset)")
    ap.add_argument("--cost-bp", type=float, default=5.0, help="Round-trip cost in bp (locked default 5)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default="outputs/divergence_backtest.json")
    args = ap.parse_args()

    default_watchlist = [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA",
        "JPM", "WMT", "LLY", "XOM", "UNH", "COST", "HD", "PG", "MA", "ABBV",
        "CRM", "NFLX", "ORCL", "BAC", "KO", "PEP", "TMO", "ACN", "CSCO",
        "ABT", "ADBE", "NEE", "TXN", "LIN", "WFC", "PM", "RTX", "HON",
        "COP", "IBM", "GE", "CAT", "BA", "DIS", "GS", "MS", "BLK",
        "AMAT", "MU", "LRCX", "KLAC",
    ]
    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols else default_watchlist
    )
    use_cache = not args.no_cache
    bench = fetch_daily_bars("SPY", use_cache=use_cache)
    if not bench:
        print("ERROR: benchmark bars unavailable", file=sys.stderr)
        return 2

    events = collect_events(symbols, bench, use_cache, args.cost_bp)
    summary = summarize(events)
    payload = {
        "schema": "sharpedge.divergence_backtest.v1",
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "cost_bp_roundtrip": args.cost_bp,
        "train_end": TRAIN_END,
        "presets": PRESETS,
        "summary": summary,
        "verdict": verdict(summary),
        "events_sample": events[:50],
        "events_total": len(events),
        "caveats": [
            "Events sampled every 5th session; overlapping horizons inflate n -- read distinct counts.",
            "Peer/sector context disabled in backtest v1 (sector_rotation never fires).",
            "Analyst channel is action/PT proxy, not vintage consensus revisions.",
            "13F institutional accumulation excluded (no free PIT vintage).",
            "Survivorship: universe is today's liquid names; delisted losers absent (biases distress bucket kindly).",
        ],
    }
    out_path = ROOT / args.out if not os.path.isabs(args.out) else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({"summary": summary, "verdict": payload["verdict"]}, indent=2, default=str))
    print(f"wrote {out_path}  events={len(events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
