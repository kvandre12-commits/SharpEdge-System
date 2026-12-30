#!/usr/bin/env python3
"""Build and publish the weekday SharpEdge morning acknowledgment card.

The card is decision support, not an order. It freezes prior-session OHLC for
SPY/NVDA/WMT, reports recent 15-minute FVG context, acknowledges scheduled
catalysts, and writes the date-keyed levels consumed by the intraday monitor.
Discord delivery is deduplicated with a receipt and retried after failures.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
COCKPIT = ROOT / "cockpit"
for import_path in (ROOT, COCKPIT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from event_calendar import build_event_radar_live, earnings_headliner_status  # noqa: E402
from scripts.send_trade_card_to_discord import send as send_discord  # noqa: E402

ET = ZoneInfo("America/New_York")
SYMBOLS = ("SPY", "NVDA", "WMT")
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
ROBINHOOD_OPTIONS_HOURS_URL = "https://robinhood.com/us/en/support/articles/options-trading-hours/"


def parse_now(value: str | None) -> dt.datetime:
    if value is None:
        return dt.datetime.now(ET)
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ET)
    return parsed.astimezone(ET)


def fetch_chart(symbol: str, *, interval: str, range_: str, timeout: int = 20) -> dict[str, Any]:
    url = YAHOO_URL.format(symbol=symbol) + f"?interval={interval}&range={range_}&includePrePost=false"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 SharpEdge/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)["chart"]
    if payload.get("error") or not payload.get("result"):
        raise RuntimeError(f"Yahoo returned no {symbol} {interval} chart")
    return payload["result"][0]


def chart_rows(chart: dict[str, Any], *, intraday: bool) -> list[dict[str, Any]]:
    quote = chart["indicators"]["quote"][0]
    rows: list[dict[str, Any]] = []
    for index, stamp in enumerate(chart.get("timestamp") or []):
        values = {name: quote.get(name, [None] * (index + 1))[index] for name in ("open", "high", "low", "close")}
        if any(value is None for value in values.values()):
            continue
        when = dt.datetime.fromtimestamp(stamp, dt.UTC).astimezone(ET)
        if intraday and not (dt.time(9, 30) <= when.time() < dt.time(16, 0)):
            continue
        rows.append({"time": when, "date": when.date(), **{key: float(value) for key, value in values.items()}})
    return rows


def completed_daily_row(rows: list[dict[str, Any]], today: dt.date) -> dict[str, Any]:
    completed = [row for row in rows if row["date"] < today]
    if not completed:
        raise RuntimeError("no completed daily bar before today")
    return completed[-1]


def latest_fvg(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the latest same-session three-candle imbalance and fill state."""
    candidates: list[dict[str, Any]] = []
    for index in range(2, len(rows)):
        first, middle, third = rows[index - 2:index + 1]
        if not (first["date"] == middle["date"] == third["date"]):
            continue
        if third["low"] > first["high"]:
            bottom, top, kind = first["high"], third["low"], "bull"
        elif third["high"] < first["low"]:
            bottom, top, kind = third["high"], first["low"], "bear"
        else:
            continue
        candidates.append({
            "index": index, "formed_at": third["time"].isoformat(), "kind": kind,
            "bottom": bottom, "top": top,
            "size_pct": (top - bottom) / ((top + bottom) / 2) * 100,
        })
    if not candidates:
        return None
    gap = candidates[-1]
    later = rows[gap.pop("index") + 1:]
    if gap["kind"] == "bull":
        gap["filled"] = any(row["low"] <= gap["bottom"] for row in later)
    else:
        gap["filled"] = any(row["high"] >= gap["top"] for row in later)
    return gap


def market_snapshot(today: dt.date) -> dict[str, dict[str, Any]]:
    snapshot: dict[str, dict[str, Any]] = {}
    for symbol in SYMBOLS:
        daily = completed_daily_row(chart_rows(fetch_chart(symbol, interval="1d", range_="1mo"), intraday=False), today)
        intraday = chart_rows(fetch_chart(symbol, interval="15m", range_="5d"), intraday=True)
        snapshot[symbol] = {
            "date": daily["date"].isoformat(),
            "open": daily["open"], "high": daily["high"],
            "low": daily["low"], "close": daily["close"],
            "fvg": latest_fvg(intraday),
        }
    return snapshot


def election_cycle(year: int) -> str:
    labels = {0: "presidential election year", 1: "post-election year", 2: "midterm election year", 3: "pre-election year"}
    return labels[year % 4]


def card_payload(today: dt.date, snapshot: dict[str, dict[str, Any]]) -> dict[str, Any]:
    spy = snapshot["SPY"]
    radar = build_event_radar_live(today=today, lookahead_days=14)
    headliners = earnings_headliner_status()
    return {
        "schema": "sharpedge.daily_acknowledgment.v1",
        "date": today.isoformat(),
        "pdl": spy["low"], "pdc": spy["close"], "pdh": spy["high"],
        "downside_intermediate": spy["low"],
        "symbols": snapshot,
        "extended_options": {
            "stock_etf_window_et": "07:30-09:25",
            "order_type": "limit",
            "session_selection": "Extended hours",
            "candidate_symbols_operator_reported": ["SPY", "QQQ", "NVDA"],
            "requires_app_eligibility_check": ["WMT"],
            "index_window_et": "20:15-09:25",
            "eligible_indexes": ["SPX", "VIX", "XSP", "RUT"],
            "source_url": ROBINHOOD_OPTIONS_HOURS_URL,
            "caveat": "Robinhood limits stock/ETF extended-hours options to a current in-app eligibility list; verify the contract before treating the window as available.",
        },
        "events": {
            "today": radar.get("events_today", []),
            "upcoming": radar.get("upcoming", []),
            "risk_window": radar.get("risk_window", False),
            "election_cycle": election_cycle(today.year),
            "earnings_tracked": headliners["tracked"],
            "earnings_missing": headliners["missing"],
            "coverage_caveat": "FOMC/QRA are curated; jobs is first-Friday approximation; JOLTS and coupon-auction schedules are not yet loaded.",
        },
        "doctrine": "FVG is context until price confirms; catalyst is the clock, not trade permission; human decides.",
    }


def _fmt_event(event: dict[str, Any]) -> str:
    days = event.get("days_to")
    proximity = "today" if days == 0 else f"in {days}d"
    return f"{event.get('date')} {event.get('label', event.get('type'))} ({proximity})"


def signal_line(signal_path: Path) -> str | None:
    """One-line cockpit signal stamp for the Discord card (fail-soft).

    Reads outputs/signal.json if present; any problem returns None and the
    card renders exactly as before. Advisory context only.
    """
    try:
        signal = json.loads(signal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    tp = signal.get("trade_permission") or {}
    gate = tp.get("trade_gate") or "?"
    score = tp.get("trade_permission_score")
    bias = tp.get("bias") or "?"
    conv = tp.get("setup_conviction") or {}
    vol = (signal.get("volatility_structure") or {}).get("volatility_state") or "unknown"
    trend = signal.get("permission_score_trend") or {}
    delta = trend.get("delta")
    parts = [f"gate {gate}", f"score {score if score is not None else '?'}", f"bias {bias}"]
    if conv.get("setup_conviction_score") is not None:
        parts.append(f"conviction {conv['setup_conviction_score']} ({conv.get('setup_gate') or '?'})")
    parts.append(f"vol {vol}")
    if isinstance(delta, int):
        parts.append(f"trend {delta:+d}")
    ts = signal.get("ts") or ""
    return " | ".join(parts) + (f" | signal {ts}" if ts else "")


def render_discord(card: dict[str, Any], signal_path: Path | None = None) -> str:
    lines = [f"**SharpEdge daily acknowledgment — {card['date']}**", ""]
    for symbol in SYMBOLS:
        row = card["symbols"][symbol]
        lines.append(f"**{symbol} prior OHLC ({row['date']}):** {row['open']:.2f} / {row['high']:.2f} / {row['low']:.2f} / {row['close']:.2f}")
        gap = row.get("fvg")
        if gap:
            state = "filled" if gap["filled"] else "open"
            lines.append(f"↳ latest 15m FVG: {gap['kind']} {gap['bottom']:.2f}–{gap['top']:.2f} ({state}, {gap['size_pct']:.2f}%)")
        else:
            lines.append("↳ latest 15m FVG: none in available 5-day tape")
    session = card["extended_options"]
    lines.extend([
        "",
        f"**Robinhood options window:** {session['stock_etf_window_et']} ET for eligible stock/ETF contracts; limit orders + Extended hours session only.",
        "**Reported candidates:** SPY, QQQ, NVDA; **WMT must be confirmed in the app.**",
    ])
    events = card["events"]
    lines.append(f"**Cycle:** {events['election_cycle']}")
    upcoming = events.get("upcoming") or []
    lines.append("**Catalysts:** " + ("; ".join(_fmt_event(event) for event in upcoming[:5]) if upcoming else "none in loaded 14-day calendar"))
    tracked = ", ".join(events["earnings_tracked"]) or "none"
    missing = ", ".join(events["earnings_missing"]) or "none"
    lines.append(f"**Earnings calendar:** loaded: {tracked}; awaiting verified dates: {missing}")
    lines.append(f"**Calendar honesty:** {events['coverage_caveat']}")
    if signal_path is not None:
        stamp = signal_line(signal_path)
        if stamp:
            lines.append(f"**Signal:** {stamp}")
    lines.extend(["", f"**Doctrine:** {card['doctrine']}", "Read-only research card — no broker action."])
    return "\n".join(lines)


def notify_failure(message: str) -> None:
    try:
        subprocess.run(["termux-notification", "--title", "SharpEdge daily card needs attention", "--content", message,
                        "--priority", "high", "--id", "sharpedge-daily-card"], timeout=15, check=False)
    except OSError:
        pass


def build_once(now: dt.datetime, output_dir: Path, *, dry_run: bool = False, post: bool = True) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    card_path = output_dir / f"{now.date().isoformat()}.json"
    receipt_path = output_dir / f"{now.date().isoformat()}.discord.json"
    if card_path.is_file():
        card = json.loads(card_path.read_text(encoding="utf-8"))
    else:
        card = card_payload(now.date(), market_snapshot(now.date()))
        if not dry_run:
            card_path.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    message = render_discord(card, signal_path=ROOT / "outputs" / "signal.json")
    if dry_run:
        return {"result": "dry_run", "card": card, "message": message}
    if not post:
        # Demoted from Discord by operator decision: the levels JSON is still
        # produced (the canonical VWAP QQQ/SMH monitor consumes it), but this
        # acknowledgment card no longer posts to the channel.
        return {"result": "built_no_discord", "card_path": str(card_path)}
    if receipt_path.is_file():
        return {"result": "already_sent", "card_path": str(card_path), "receipt_path": str(receipt_path)}
    receipt = send_discord(message)
    receipt_path.write_text(json.dumps({"sent_at": now.isoformat(), "discord": receipt}, indent=2) + "\n", encoding="utf-8")
    return {"result": "sent", "card_path": str(card_path), "receipt_path": str(receipt_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--now")
    parser.add_argument("--output-dir", default=str(ROOT / "data" / "market_discord"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-discord", action="store_true",
                        help="build and persist the levels JSON but do not post the card to Discord")
    args = parser.parse_args()
    now = parse_now(args.now)
    if now.weekday() >= 5:
        print(json.dumps({"result": "weekend"}))
        return 0
    try:
        result = build_once(now, Path(args.output_dir), dry_run=args.dry_run, post=not args.no_discord)
    except Exception as exc:  # scheduler must log a useful, retryable failure
        notify_failure(str(exc))
        print(json.dumps({"result": "error", "reason": str(exc)}))
        return 1
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
