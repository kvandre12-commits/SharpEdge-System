#!/usr/bin/env python3
"""Notify the Android operator when today's conditional trade card activates.

Read-only market-data monitor. It never connects to a broker or submits orders.
The evaluator is intentionally conservative: two completed five-minute closes,
cross-market confirmation, and post-open timing are mandatory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
import urllib.request
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from episode_ledger import record_and_settle
from send_trade_card_to_discord import send as send_discord

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cockpit"))
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
SYMBOLS = ("SPY", "QQQ", "NVDA", "SMH")


def fetch_symbol(symbol: str, timeout: int = 15) -> dict[str, Any]:
    url = YAHOO_URL.format(symbol=symbol) + "?interval=1m&range=1d&includePrePost=true"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    rows = []
    for values in zip(
        result["timestamp"],
        quote["high"],
        quote["low"],
        quote["close"],
        quote["volume"],
    ):
        stamp, high, low, close, volume = values
        if close is None:
            continue
        rows.append(
            {
                "time": dt.datetime.fromtimestamp(stamp, dt.UTC).astimezone(ET),
                "high": float(high if high is not None else close),
                "low": float(low if low is not None else close),
                "close": float(close),
                "volume": float(volume or 0),
            }
        )
    return {
        "symbol": symbol,
        "previous_close": float(result["meta"].get("chartPreviousClose") or 0),
        "rows": rows,
    }


def five_minute_bars(rows: list[dict[str, Any]], now: dt.datetime) -> list[dict[str, Any]]:
    buckets: dict[dt.datetime, list[dict[str, Any]]] = {}
    for row in rows:
        stamp = row["time"].replace(minute=(row["time"].minute // 5) * 5, second=0, microsecond=0)
        buckets.setdefault(stamp, []).append(row)
    bars = []
    for stamp, group in sorted(buckets.items()):
        if stamp + dt.timedelta(minutes=5) > now:
            continue
        bars.append(
            {
                "time": stamp,
                "high": max(row["high"] for row in group),
                "low": min(row["low"] for row in group),
                "close": group[-1]["close"],
                "volume": sum(row["volume"] for row in group),
            }
        )
    return bars


def vwap(rows: list[dict[str, Any]]) -> float | None:
    volume = sum(row["volume"] for row in rows)
    if volume <= 0:
        return None
    return sum(row["close"] * row["volume"] for row in rows) / volume


def session_packet(source: dict[str, Any], now: dt.datetime) -> dict[str, Any]:
    rows = [row for row in source["rows"] if row["time"].date() == now.date()]
    premarket = [row for row in rows if dt.time(4, 0) <= row["time"].time() < dt.time(9, 30)]
    regular_rows = [row for row in rows if dt.time(9, 30) <= row["time"].time() <= dt.time(16, 0)]
    regular_5m = five_minute_bars(regular_rows, now)
    return {
        "symbol": source["symbol"],
        "previous_close": source["previous_close"],
        "last": rows[-1]["close"] if rows else None,
        "premarket_high": max((row["high"] for row in premarket), default=None),
        "premarket_low": min((row["low"] for row in premarket), default=None),
        "vwap": vwap([*premarket, *regular_rows]),
        "regular_5m": regular_5m,
        "session_low": min((row["low"] for row in rows), default=None),
    }


def above_vwap(packet: dict[str, Any]) -> bool:
    bars = packet["regular_5m"]
    value = packet["vwap"]
    return bool(value is not None and len(bars) >= 2 and all(bar["close"] > value for bar in bars[-2:]))


def below_vwap(packet: dict[str, Any]) -> bool:
    bars = packet["regular_5m"]
    value = packet["vwap"]
    return bool(value is not None and len(bars) >= 2 and all(bar["close"] < value for bar in bars[-2:]))


def evaluate(
    packets: dict[str, dict[str, Any]],
    now: dt.datetime,
    *,
    pdl: float,
    pdc: float,
    pdh: float,
    downside_intermediate: float,
) -> dict[str, Any]:
    spy = packets["SPY"]
    pm_high = spy["premarket_high"]
    pm_low = spy["premarket_low"]
    gate = max(value for value in (pm_high, pdl) if value is not None)
    base = {
        "checked_at": now.isoformat(),
        "spot": spy["last"],
        "premarket_high": pm_high,
        "premarket_low": pm_low,
        "vwap": spy["vwap"],
        "bull_gate": gate,
        "gap_target": pdc,
        "upper_target": pdh,
        "downside_intermediate": downside_intermediate,
    }
    if now.time() < dt.time(9, 40):
        return {**base, "state": "waiting", "reason": "waiting for two completed post-open five-minute bars"}
    bars = spy["regular_5m"]
    if len(bars) < 2 or spy["vwap"] is None:
        return {**base, "state": "waiting", "reason": "post-open bars or VWAP unavailable"}

    cross_bull = above_vwap(packets["QQQ"]) and above_vwap(packets["SMH"])
    nvda_bars = packets["NVDA"]["regular_5m"]
    nvda_stable = len(nvda_bars) >= 4 and nvda_bars[-1]["low"] > min(bar["low"] for bar in nvda_bars[-4:-1])
    spy_accepts_gate = all(bar["close"] > gate for bar in bars[-2:])
    if spy_accepts_gate and cross_bull and nvda_stable:
        if gate >= pdc or (spy["last"] or 0) >= pdc:
            return {
                **base,
                "state": "bull_completed_no_chase",
                "reason": "bull confirmation arrived after the gap objective was already reached",
                "evidence": ["two SPY closes above gate", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
            }
        return {
            **base,
            "state": "bull_activated",
            "reason": "repair branch confirmed",
            "invalidation": gate,
            "targets": [pdc, pdh],
            "evidence": ["two SPY closes above gate", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
        }

    recent = bars[-6:]
    failed_vwap_reclaim = any(bar["high"] >= spy["vwap"] for bar in recent[:-2]) and below_vwap(spy)
    cross_bear = below_vwap(packets["QQQ"]) and below_vwap(packets["SMH"])
    if failed_vwap_reclaim and cross_bear:
        targets = [downside_intermediate]
        if pm_low is not None:
            targets.append(pm_low)
        evidence = ["two SPY closes below VWAP", "failed VWAP reclaim", "QQQ/SMH below VWAP"]
        if (spy["last"] or 0) <= downside_intermediate:
            return {
                **base,
                "state": "bear_completed_no_chase",
                "reason": "bear confirmation observed after the first downside objective was already reached",
                "invalidation": spy["vwap"],
                "targets": targets,
                "evidence": evidence,
            }
        return {
            **base,
            "state": "bear_activated",
            "reason": "continuation branch confirmed after failed VWAP reclaim",
            "invalidation": spy["vwap"],
            "targets": targets,
            "evidence": evidence,
        }

    return {
        **base,
        "state": "waiting",
        "reason": "neither branch has full price and cross-market confirmation",
        "evidence": {
            "spy_accepts_gate": spy_accepts_gate,
            "cross_bull": cross_bull,
            "nvda_stable": nvda_stable,
            "failed_vwap_reclaim": failed_vwap_reclaim,
            "cross_bear": cross_bear,
        },
    }


def notification_text(card: dict[str, Any]) -> tuple[str, str]:
    state = card["state"]
    spot = card.get("spot")
    if state == "bull_activated":
        targets = " → ".join(f"{value:.2f}" for value in card["targets"])
        return "SharpEdge BULL card activated", f"SPY {spot:.2f} | hold > {card['invalidation']:.2f} | targets {targets} | operator decision required"
    if state == "bear_activated":
        targets = " → ".join(f"{value:.2f}" for value in card["targets"])
        return "SharpEdge BEAR card activated", f"SPY {spot:.2f} | fail < {card['invalidation']:.2f} | targets {targets} | operator decision required"
    if state == "bear_completed_no_chase":
        return "SharpEdge downside target completed", f"SPY {spot:.2f} | first bear target already passed; no-chase card"
    return "SharpEdge upside target completed", f"SPY {spot:.2f} | confirmation arrived after target; no-chase card"


def discord_text(card: dict[str, Any]) -> str:
    title, content = notification_text(card)
    evidence = card.get("evidence") or []
    if isinstance(evidence, list):
        evidence_text = "\n".join(f"- {item}" for item in evidence)
    else:
        evidence_text = "- conditional evidence packet available in local receipt"
    return (
        f" **{title}**\n"
        f"{content}\n\n"
        f"**Evidence**\n{evidence_text}\n\n"
        f"Checked: `{card.get('checked_at')}`\n"
        "**Read-only alert — no broker action was placed.**"
    )


def termux_notify(card: dict[str, Any], notification_id: int, *, prefix: str = "") -> None:
    title, content = notification_text(card)
    subprocess.run(
        [
            "termux-notification",
            "--id",
            str(notification_id),
            "--title",
            f"{prefix}{title}",
            "--content",
            content,
            "--priority",
            "high",
            "--sound",
            "--vibrate",
            "250,150,250",
        ],
        check=True,
    )


def _safe_discord_receipt(receipt: Any) -> dict[str, Any]:
    if isinstance(receipt, list):
        receipt = receipt[-1] if receipt else {}
    if not isinstance(receipt, dict):
        return {}
    return {
        key: receipt.get(key)
        for key in ("id", "channel_id", "timestamp", "webhook_id")
        if receipt.get(key) is not None
    }


def deliver(card: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.discord:
        try:
            receipt = send_discord(discord_text(card))
            return {"channel": "discord", "receipt": _safe_discord_receipt(receipt)}
        except Exception:
            termux_notify(card, args.notification_id, prefix="Discord fallback — ")
            return {"channel": "termux_fallback", "receipt": {}}
    termux_notify(card, args.notification_id)
    return {"channel": "termux", "receipt": {}}


def load_state(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"notified_states": []}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def derive_levels_from_bars(
    daily_bars: list[dict[str, Any]],
    intraday_rows: list[dict[str, Any]],
    today_iso: str,
) -> tuple[float, float, float, float | None]:
    """(PDL, PDC, PDH, downside_intermediate) from data -- NO hardcoded day.

    Reuses the single source of truth in trade_card_levels so the live monitor
    and the fresh-card generator can never disagree on how levels are derived.
    """
    from trade_card_levels import build_reference_map

    ref = build_reference_map(daily_bars, intraday_rows, today_iso)
    return ref["PDL"], ref["PDC"], ref["PDH"], ref["downside_intermediate"]


def fetch_and_derive_levels(
    symbol: str, today_iso: str, *, timeout: int = 20
) -> tuple[float, float, float, float | None]:
    import market_data_sources as mds
    from trade_card_levels import parse_daily_bars

    daily = parse_daily_bars(
        mds.fetch_yahoo_chart_result(symbol, interval="1d", range_="1mo", timeout=timeout)
    )
    intraday, _src = mds.fetch_yahoo_full_day_1m_rows(symbol, timeout=timeout)
    intraday = [r for r in intraday if r.get("date") in (None, today_iso)]
    return derive_levels_from_bars(daily, intraday, today_iso)


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    """Fill date / levels / output paths. Date defaults to today ET; any level
    not explicitly passed is auto-derived from data (fixes the frozen-day
    hardcode that made every run re-judge the tape against one stale session).
    """
    args.date = (args.date or "").strip() or dt.datetime.now(ET).date().isoformat()
    if None in (args.pdl, args.pdc, args.pdh, args.downside_intermediate):
        pdl, pdc, pdh, dsi = fetch_and_derive_levels("SPY", args.date)
        args.pdl = args.pdl if args.pdl is not None else pdl
        args.pdc = args.pdc if args.pdc is not None else pdc
        args.pdh = args.pdh if args.pdh is not None else pdh
        args.downside_intermediate = (
            args.downside_intermediate if args.downside_intermediate is not None else dsi
        )
    if not args.output:
        args.output = f"outputs/{args.date}_trade_card_live.json"
    if not args.state:
        args.state = f"outputs/{args.date}_trade_card_monitor_state.json"
    return args


def run(args: argparse.Namespace) -> None:
    args = resolve_args(args)
    state_path = Path(args.state)
    output_path = Path(args.output)
    while True:
        now = dt.datetime.now(ET)
        if now.date() != dt.date.fromisoformat(args.date) or now.time() > dt.time(16, 5):
            break
        try:
            sources = {symbol: fetch_symbol(symbol) for symbol in SYMBOLS}
            packets = {symbol: session_packet(source, now) for symbol, source in sources.items()}
            card = evaluate(
                packets,
                now,
                pdl=args.pdl,
                pdc=args.pdc,
                pdh=args.pdh,
                downside_intermediate=args.downside_intermediate,
            )
            write_json(output_path, card)
            episode_db = getattr(args, "episode_db", None)
            if episode_db and isinstance(card.get("spot"), (int, float)) and not isinstance(card.get("spot"), bool):
                try:
                    record_and_settle(episode_db, card, sources["SPY"]["rows"], now)
                except Exception as ledger_exc:
                    error_path = ROOT / "runtime_logs" / "episode_ledger_errors.jsonl"
                    error_path.parent.mkdir(parents=True, exist_ok=True)
                    with error_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"checked_at": now.isoformat(), "error": str(ledger_exc)}) + "\n")
            state = load_state(state_path)
            notified = set(state.get("notified_states") or [])
            alert_states = {
                "bull_activated",
                "bear_activated",
                "bull_completed_no_chase",
                "bear_completed_no_chase",
            }
            if card["state"] in alert_states and card["state"] not in notified:
                delivery = deliver(card, args)
                notified.add(card["state"])
                write_json(
                    state_path,
                    {
                        "notified_states": sorted(notified),
                        "last_notification": card,
                        "last_delivery": delivery,
                    },
                )
        except Exception as exc:
            write_json(output_path, {"state": "error", "checked_at": now.isoformat(), "reason": str(exc)})
        if args.once:
            break
        time.sleep(args.interval)


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--date", default="", help="YYYY-MM-DD (default: today ET)")
    out.add_argument("--pdl", type=float, default=None, help="auto-derived if omitted")
    out.add_argument("--pdc", type=float, default=None, help="auto-derived if omitted")
    out.add_argument("--pdh", type=float, default=None, help="auto-derived if omitted")
    out.add_argument(
        "--downside-intermediate", type=float, default=None,
        help="auto-derived (overnight balance high) if omitted",
    )
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--notification-id", type=int, default=12042026)
    out.add_argument("--discord", action="store_true")
    out.add_argument("--state", default="", help="default: outputs/<date>_trade_card_monitor_state.json")
    out.add_argument("--output", default="", help="default: outputs/<date>_trade_card_live.json")
    out.add_argument("--episode-db", default=str(ROOT / "data" / "spy_truth.db"))
    out.add_argument("--once", action="store_true")
    out.add_argument("--wake-lock", action="store_true")
    return out


def main() -> None:
    args = parser().parse_args()
    if args.wake_lock:
        subprocess.run(["termux-wake-lock"], check=False)
    try:
        run(args)
    finally:
        if args.wake_lock:
            subprocess.run(["termux-wake-unlock"], check=False)


if __name__ == "__main__":
    main()
