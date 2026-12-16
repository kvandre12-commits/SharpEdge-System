#!/usr/bin/env python3
"""SharpEdge divergence scanner: new lows, improving business.

Scans a liquid universe for names (a) approaching 52w lows / in drawdown,
(b) whose knowable fundamentals are improving, (c) with relative-strength,
volume-climax, earnings-surprise, analyst-proxy and insider-accumulation
evidence attached -- each labeled with what it is and is not.

Decision-support only. This scanner never places orders; candidates still
go through the operator approval gate (sharpedge-execution-governance).

Usage:
  python3 scripts/scan_new_lows_divergence.py [--symbols AAPL,NVDA,...]
      [--universe sp500|watchlist|custom] [--no-cache]
      [--out outputs/divergence_scan_latest.json]

Default universe: S&P 500 constituents fetched from Wikipedia (cached),
fallback to a built-in liquid watchlist if the fetch fails.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import date, datetime, timezone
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
    fetch_sector,
)
from divergence_scanner.fundamentals import build_snapshot, peer_relative_strength  # noqa: E402
from divergence_scanner.taxonomy import classify  # noqa: E402

BENCHMARK = "SPY"
WIKIPEDIA_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Fallback liquid watchlist (only used if the constituent fetch fails).
FALLBACK_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA",
    "JPM", "WMT", "LLY", "XOM", "UNH", "COST", "HD", "PG", "MA", "ABBV",
    "CRM", "NFLX", "ORCL", "BAC", "KO", "PEP", "TMO", "ACN", "CSCO",
    "ABT", "ADBE", "NEE", "TXN", "LIN", "WFC", "PM", "RTX", "HON",
    "COP", "IBM", "GE", "CAT", "BA", "DIS", "GS", "MS", "BLK", "SCHW",
    "SPG", "PLD", "EQIX", "AMAT", "MU", "LRCX", "KLAC", "MELI", "SHOP",
]


def fetch_sp500_universe(cache: bool = True) -> list[str]:
    cache_file = ROOT / "data" / "sp500_universe.json"
    if cache and cache_file.exists():
        try:
            return json.loads(cache_file.read_text())
        except Exception:
            pass
    symbols: list[str] = []
    try:
        import io
        import urllib.request

        req = urllib.request.Request(WIKIPEDIA_SP500, headers={"User-Agent": "SharpEdge-Research/1.0"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
        import pandas as pd

        tables = pd.read_html(io.StringIO(html))
        frame = tables[0]
        col = "Symbol" if "Symbol" in frame.columns else frame.columns[0]
        symbols = [str(s).replace(".", "-").strip().upper() for s in frame[col].tolist()]
        symbols = [s for s in symbols if s and s.isalpha()]
    except Exception:
        symbols = []
    if not symbols:
        return list(FALLBACK_WATCHLIST)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(symbols))
    except Exception:
        pass
    return symbols


def scan_symbol(
    symbol: str,
    benchmark_bars: list[dict[str, Any]],
    use_cache: bool = True,
    peer_map: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    bars = fetch_daily_bars(symbol, use_cache=use_cache)
    if not bars:
        return None
    feats = compute_price_features(symbol, bars, benchmark_bars)
    if feats is None:
        return None
    # Liquidity guard: cheap stocks with no dollar volume are not candidates.
    if feats.close < float(PRESETS["min_price"]):
        return None
    if (feats.dollar_volume_20d or 0) < float(PRESETS["min_dollar_volume_20d"]):
        return None

    as_of = date.fromisoformat(feats.as_of)
    traj = fetch_quarterly(symbol, use_cache)
    prints = fetch_earnings_prints(symbol, use_cache)
    actions = fetch_analyst_actions(symbol, use_cache)
    flows = fetch_insider_flows(symbol, use_cache)
    snap = build_snapshot(symbol, as_of, traj, prints, actions, flows)

    sector = (peer_map or {}).get(symbol)
    result: dict[str, Any] = {
        "symbol": symbol,
        "sector": sector,
        "price": feats.to_dict(),
        "fundamentals": snap.to_dict(),
    }
    result["_snap_obj"] = snap
    result["_feats_obj"] = feats
    return result


def attach_peer_context(rows: list[dict[str, Any]]) -> None:
    """Compute peer RS percentile + peer drawdown per sector, in-place."""
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        sec = r.get("sector") or "_unknown"
        by_sector.setdefault(sec, []).append(r)
    for sec, members in by_sector.items():
        slopes = [m["_feats_obj"].rs_slope_21d for m in members]
        drawdowns = [
            m["_feats_obj"].drawdown_52w
            for m in members
            if m["_feats_obj"].drawdown_52w is not None
        ]
        med_dd = statistics.median(drawdowns) if len(drawdowns) >= 3 else None
        for m in members:
            m["_peer_rs_pct"] = peer_relative_strength(m["_feats_obj"].rs_slope_21d, slopes)
            m["_peer_dd_median"] = med_dd


def finalize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        cls = classify(
            r["_feats_obj"],
            r["_snap_obj"],
            peer_rs_percentile=r.get("_peer_rs_pct"),
            peer_drawdown_median=r.get("_peer_dd_median"),
        )
        rec = {
            "symbol": r["symbol"],
            "sector": r.get("sector"),
            "taxonomy": cls.taxonomy,
            "is_candidate": cls.is_candidate,
            "capitulation_overlay": cls.capitulation_overlay,
            "divergence_score": cls.divergence_score,
            "reasons": cls.reasons,
            "vetoes": cls.vetoes,
            "evidence": cls.evidence,
            "price": r["price"],
            "fundamentals": r["fundamentals"],
        }
        out.append(rec)
    # Candidates first (highest divergence), then capitulation, then rest.
    rank = {"temporary_distress": 0, "capitulation": 1, "sector_rotation": 2,
            "unclassified": 3, "structural_decline": 4, "insufficient_data": 5}
    out.sort(key=lambda x: (rank.get(x["taxonomy"], 9), -(x["divergence_score"] or -999)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", default="", help="Comma list; overrides universe")
    ap.add_argument("--universe", default="sp500", choices=["sp500", "watchlist"])
    ap.add_argument("--limit", type=int, default=0, help="Cap universe size (0=all)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default="outputs/divergence_scan_latest.json")
    args = ap.parse_args()

    use_cache = not args.no_cache
    bench_bars = fetch_daily_bars(BENCHMARK, use_cache=use_cache)
    if not bench_bars:
        print(f"WARN: benchmark {BENCHMARK} bars unavailable; RS will be empty", file=sys.stderr)

    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    elif args.universe == "watchlist":
        symbols = list(FALLBACK_WATCHLIST)
    else:
        symbols = fetch_sp500_universe(cache=use_cache)
    if args.limit > 0:
        symbols = symbols[: args.limit]

    # Sector map for peer grouping (best-effort, cached: get_info is slow
    # and sectors barely change; cache file data/divergence_cache/_sectors.json).
    sector_cache_file = ROOT / "data" / "divergence_cache" / "_sectors.json"
    sector_cache: dict[str, str | None] = {}
    if use_cache and sector_cache_file.exists():
        try:
            sector_cache = json.loads(sector_cache_file.read_text())
        except Exception:
            sector_cache = {}
    peer_map: dict[str, str | None] = {}
    rows: list[dict[str, Any]] = []
    for i, sym in enumerate(symbols):
        if sym in sector_cache:
            sec = sector_cache[sym]
        else:
            try:
                sec = fetch_sector(sym)
            except Exception:
                sec = None
            sector_cache[sym] = sec
        peer_map[sym] = sec  # type: ignore[assignment]
        got = scan_symbol(sym, bench_bars, use_cache=use_cache, peer_map=peer_map)  # type: ignore[arg-type]
        if got is not None:
            rows.append(got)
        if (i + 1) % 50 == 0:
            print(f"  scanned {i+1}/{len(symbols)} ...", file=sys.stderr)
    try:
        sector_cache_file.parent.mkdir(parents=True, exist_ok=True)
        sector_cache_file.write_text(json.dumps(sector_cache))
    except Exception:
        pass

    attach_peer_context(rows)
    results = finalize(rows)

    payload = {
        "schema": "sharpedge.divergence_scan.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": BENCHMARK,
        "presets": PRESETS,
        "universe_size": len(symbols),
        "scanned": len(results),
        "candidates": [r for r in results if r["is_candidate"]],
        "capitulation_overlay": [r for r in results if r["capitulation_overlay"]],
        "all": results,
        "caveats": [
            "Analyst signal is an action/price-target PROXY, not vintage consensus revisions (no free PIT source).",
            "Quarterly fundamentals available period_end+45d (conservative 10-Q lag); period-end dating would be lookahead.",
            "Institutional 13F accumulation NOT included: no free PIT vintage history; snapshot holders would leak future info in backtests.",
            "Decision-support only; orders still require operator approval gate.",
        ],
    }
    out_path = ROOT / args.out if not os.path.isabs(args.out) else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str))

    cands = payload["candidates"]
    print(f"SharpEdge divergence scan  scanned={len(results)}/{len(symbols)}")
    print(f"candidates (temporary_distress near lows): {len(cands)}")
    for r in cands:
        ev = r["evidence"]
        print(
            f"  {r['symbol']:6s} div={r['divergence_score']} "
            f"52wLowDist={ev.get('pct_above_52w_low')} dd={ev.get('drawdown_52w')} "
            f"revYoY={ev.get('revenue_yoy')} beatStreak={ev.get('beat_streak')} "
            f"capit={r['capitulation_overlay']}"
        )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
