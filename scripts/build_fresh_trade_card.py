"""Generate a FRESH SharpEdge trade card from live data, every day.

This replaces the hand-fed / hardcoded reference map in
``monitor_trade_card_activation.py`` (which defaulted PDH/PDL/PDC and the date
to one frozen day). It:

1. derives the reference map from real data (prior completed session for
   PDH/PDL/PDC, today's premarket for the rails) via ``trade_card_levels``;
2. builds the bull-repair / bear-continuation branch plan off those numbers;
3. writes a structured card (``outputs/<date>_trade_card_fresh.json``);
4. optionally emits the Android operator packet and (with --serve) writes it to
   the phone feed path.

It does ONE pass and exits (no daemon). Run it on a schedule (cron) for a fresh
card each session. Live bull/bear ACTIVATION monitoring remains the job of
monitor_trade_card_activation.py.

The data-assembly step (``assemble_card``) is pure/offline-testable; only
``main`` touches the network.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cockpit"))

from trade_card_levels import build_reference_map  # noqa: E402

ET = ZoneInfo("America/New_York")
TRADE_CARD_SCHEMA = "sharpedge.trade_card.v1"


def _round(value: Any) -> Any:
    return round(value, 2) if isinstance(value, (int, float)) else value


def assemble_card(
    daily_bars: list[dict[str, Any]],
    intraday_rows: list[dict[str, Any]],
    today_iso: str,
    *,
    generated_at: str,
    spot: float | None,
    balance_cutoff_min: int = 480,
) -> dict[str, Any]:
    """Build the structured trade card from already-fetched data."""
    # Bind intraday rails to TODAY only. On a closed market the range=1d fetch
    # returns the previous session's premarket; using it here would leak a
    # stale rail into today's card. Rows carrying no date (unit tests) pass
    # through.
    session_rows = [
        row for row in intraday_rows if row.get("date") in (None, today_iso)
    ]
    ref = build_reference_map(
        daily_bars, session_rows, today_iso, balance_cutoff_min=balance_cutoff_min
    )
    total_vol = sum(row.get("volume", 0) for row in session_rows)
    vwap = (
        round(
            sum(row["close"] * row.get("volume", 0) for row in session_rows)
            / total_vol,
            2,
        )
        if total_vol > 0
        else None
    )
    ref["vwap"] = vwap
    ref["live_premarket"] = ref.get("premarket_high") is not None
    pdc = ref["PDC"]
    day_chg = (
        round((spot - pdc) / pdc * 100, 3)
        if isinstance(spot, (int, float)) and pdc
        else None
    )
    gate = ref["bull_gate"]
    branches = {
        "bull_repair": {
            "bias": "CALLS",
            "trigger": gate,
            "invalidation": gate,
            "objectives": [ref["gap_target"], ref["upper_target"]],
            "conditions": [
                f"Reclaim and accept above the bull gate {_round(gate)} "
                f"(max of premarket high and PDL).",
                "Two completed 5-minute closes above the gate, or a holding retest.",
                "QQQ and SMH confirm above VWAP; NVDA stops making fresh lows.",
                "Participation present after the cash open.",
            ],
            "objective_labels": [
                f"gap fill {_round(ref['gap_target'])} (PDC)",
                f"upper objective {_round(ref['upper_target'])} (PDH)",
            ],
        },
        "bear_continuation": {
            "bias": "PUTS",
            "trigger": ref["PDL"],
            "invalidation": ref["vwap"],
            "objectives": [ref["downside_intermediate"], ref["premarket_low"]],
            "conditions": [
                f"Reject {_round(ref['PDL'])} (PDL) or fail a recovery back above it.",
                "Lose the premarket VWAP and fail its reclaim.",
                "QQQ/SMH confirm weakness; NVDA stays under pressure.",
                "Participation present after the cash open.",
            ],
            "objective_labels": [
                f"overnight balance high {_round(ref['downside_intermediate'])}",
                f"premarket low {_round(ref['premarket_low'])}",
            ],
        },
    }
    stand_down = [
        "Before the regular-session open / first post-open 5-minute bars.",
        "Price trapped between VWAP and the bull gate without acceptance.",
        "SPY moves without QQQ/SMH confirmation.",
        "Entry only appears after an objective has already been reached.",
    ]
    return {
        "schema": TRADE_CARD_SCHEMA,
        "symbol": "SPY",
        "date": today_iso,
        "generated_at": generated_at,
        "card_state": "PLAN - auto-derived reference map (pre-confirmation)",
        "authority": "BLOCKED pending post-open confirmation",
        "spot": _round(spot),
        "day_chg": day_chg,
        "reference_map": ref,
        "branches": branches,
        "stand_down": stand_down,
    }


# --------------------------------------------------------------------------
# Network orchestration (not unit tested; thin glue over market_data_sources)
# --------------------------------------------------------------------------
def _fetch_live(symbol: str, timeout: int) -> tuple[list[dict], list[dict]]:
    import market_data_sources as mds
    from trade_card_levels import parse_daily_bars

    daily_result = mds.fetch_yahoo_chart_result(
        symbol, interval="1d", range_="1mo", timeout=timeout
    )
    daily_bars = parse_daily_bars(daily_result)
    intraday_rows, _src = mds.fetch_yahoo_full_day_1m_rows(symbol, timeout=timeout)
    return daily_bars, intraday_rows


def _latest_spot(intraday_rows: list[dict], today_iso: str) -> float | None:
    today_rows = [r for r in intraday_rows if r.get("date") == today_iso]
    rows = today_rows or intraday_rows
    return rows[-1]["close"] if rows else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default="", help="YYYY-MM-DD (default: today ET)")
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--balance-cutoff-min", type=int, default=480)
    ap.add_argument(
        "--output",
        default="",
        help="structured card path (default outputs/<date>_trade_card_fresh.json)",
    )
    ap.add_argument(
        "--packet",
        default="",
        help="also write an Android operator packet to this path",
    )
    ap.add_argument(
        "--serve",
        action="store_true",
        help="write the packet to the live phone feed path",
    )
    args = ap.parse_args(argv)

    now = dt.datetime.now(ET)
    today_iso = args.date.strip() or now.date().isoformat()

    daily_bars, intraday_rows = _fetch_live(args.symbol, args.timeout)
    spot = _latest_spot(intraday_rows, today_iso)
    card = assemble_card(
        daily_bars,
        intraday_rows,
        today_iso,
        generated_at=now.isoformat(),
        spot=spot,
        balance_cutoff_min=args.balance_cutoff_min,
    )

    out_path = Path(args.output or f"outputs/{today_iso}_trade_card_fresh.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    print(
        json.dumps(
            {
                "date": card["date"],
                "spot": card["spot"],
                "day_chg": card["day_chg"],
                "PDH": card["reference_map"]["PDH"],
                "PDL": card["reference_map"]["PDL"],
                "PDC": card["reference_map"]["PDC"],
                "prior_session": card["reference_map"]["prior_session_date"],
                "bull_gate": card["reference_map"]["bull_gate"],
                "downside_intermediate": card["reference_map"]["downside_intermediate"],
            },
            indent=2,
        )
    )

    packet_path = args.packet
    if args.serve and not packet_path:
        packet_path = (
            "phone_companion/views/trading/sharpedge_android_operator_import.json"
        )
    if packet_path:
        sys.path.insert(0, str(ROOT / "phone_companion"))
        from build_trade_card_operator_packet import build_signal_from_trade_card

        signal = build_signal_from_trade_card(card)
        Path(packet_path).parent.mkdir(parents=True, exist_ok=True)
        Path(packet_path).write_text(
            json.dumps(signal, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote operator packet -> {packet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
