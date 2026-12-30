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
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from episode_ledger import record_and_settle
from outcome_first_targets import outcome_first_targets
from send_trade_card_to_discord import send as send_discord

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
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


def _bollinger_widths(closes: list[float], window: int = 20) -> list[float]:
    widths = []
    for end in range(window, len(closes) + 1):
        sample = closes[end - window : end]
        middle = sum(sample) / window
        if not middle:
            widths.append(0.0)
            continue
        variance = sum((value - middle) ** 2 for value in sample) / window
        widths.append((4 * variance**0.5) / middle)
    return widths


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    frac = pos - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def volatility_read(packet: dict[str, Any]) -> dict[str, Any]:
    """Realized-vol read on the session's completed 5m closes.

    Mirrors cockpit/setups.read_volatility_structure (Bollinger-width slope
    + compression vs own history) so the card you trade off carries the same
    vol language as the cockpit. Advisory context only: nothing gates on it.
    """
    closes = [float(bar["close"]) for bar in packet.get("regular_5m", [])]
    bars = packet.get("regular_5m", [])
    widths = _bollinger_widths(closes)
    if len(widths) < 4:
        return {"volatility_state": "unknown", "volatility_context": "vol unknown (insufficient 5m history)"}
    width_now = widths[-1]
    history = widths[-50:]
    threshold = _quantile(history, 0.2)
    compression = width_now <= threshold
    slope = width_now - widths[-4]
    # Mirror cockpit/setups.read_volatility_structure exactly: squeeze needs
    # compression AND a narrow 8-bar channel (<0.3% of spot).
    channel = bars[-8:] if len(bars) >= 8 else bars
    last_close = closes[-1] if closes else 0.0
    channel_pct = 0.0
    if channel and last_close:
        channel_pct = (max(float(b["high"]) for b in channel) - min(float(b["low"]) for b in channel)) / last_close
    narrow_channel = bool(channel) and channel_pct < 0.003
    if compression and narrow_channel:
        state = "squeeze"
    elif slope < -0.0005:
        state = "contraction"
    elif slope > 0.0005:
        state = "expansion"
    else:
        state = "normal"
    width_pct = width_now * 100
    context = f"vol {state} (BB width {width_pct:.2f}%"
    if compression:
        context += ", compressed vs own history"
    context += ")"
    return {
        "volatility_state": state,
        "volatility_context": context,
        "bollinger_width_pct": round(width_pct, 3),
        "volatility_compressed": compression,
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
    vol = volatility_read(spy)
    base = {
        "checked_at": now.isoformat(),
        "spot": spy["last"],
        "volatility_state": vol["volatility_state"],
        "volatility_context": vol["volatility_context"],
        "bollinger_width_pct": vol.get("bollinger_width_pct"),
        "volatility_compressed": vol.get("volatility_compressed"),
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
        # Outcome-first (2026-12-22): graded primary = 1R from the card's own
        # invalidation; gap/PDH stay as stretch context, never the grade.
        return {
            **base,
            "state": "bull_activated",
            "reason": "repair branch confirmed",
            "invalidation": gate,
            "targets": outcome_first_targets("bull", spy["last"], gate, [pdc, pdh]),
            "evidence": ["two SPY closes above gate", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
        }

    recent = bars[-6:]
    failed_vwap_reclaim = any(bar["high"] >= spy["vwap"] for bar in recent[:-2]) and below_vwap(spy)
    cross_bear = below_vwap(packets["QQQ"]) and below_vwap(packets["SMH"])
    if failed_vwap_reclaim and cross_bear:
        # Outcome-first (2026-12-22): graded primary = 1R from VWAP invalidation;
        # downside_intermediate/premarket low stay as stretch context only.
        targets = outcome_first_targets("bear", spy["last"], spy["vwap"], [downside_intermediate, pm_low])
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


def _invalidation_breach(spot: Any, direction: str, level: Any) -> bool:
    """Strict cross of the ORIGINAL pre-committed invalidation level (R2).

    Equal-to-level is not a loss (the thesis level still holds). Garbage or
    missing inputs never fire. This reports the activation's own committed
    level; it introduces no new strategy logic.
    """
    if isinstance(spot, bool) or isinstance(level, bool):
        return False
    if not isinstance(spot, (int, float)) or not isinstance(level, (int, float)):
        return False
    if direction == "bull":
        return float(spot) < float(level)
    if direction == "bear":
        return float(spot) > float(level)
    return False


def _stored_activation(state: dict[str, Any], direction: str) -> dict[str, Any] | None:
    """The pre-committed activation card for one direction, if ever notified."""
    activations = state.get("activations")
    if isinstance(activations, dict):
        card = activations.get(direction)
        if isinstance(card, dict) and card:
            return card
    last = state.get("last_notification")
    if isinstance(last, dict) and str(last.get("state") or "") == f"{direction}_activated":
        return last
    return None


def _invalidation_tap(card: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    """Build the one-time thesis-death card for an already-activated branch.

    Fires only when the matching activation was previously notified and its
    STORED invalidation level is crossed by current spot. The level is the
    activation's own pre-commitment, never recomputed. Returns None
    (silent) for never-activated branches or an already-tapped invalidation.
    """
    notified = set(state.get("notified_states") or [])
    for direction in ("bull", "bear"):
        tap_state = f"{direction}_invalidated"
        if tap_state in notified or f"{direction}_activated" not in notified:
            continue
        activation = _stored_activation(state, direction)
        if activation is None:
            continue
        level = activation.get("invalidation")
        if not _invalidation_breach(card.get("spot"), direction, level):
            continue
        tap = dict(card)
        tap.update(
            {
                "state": tap_state,
                "reason": "pre-committed invalidation crossed; thesis is dead",
                "invalidation": level,
                "targets": activation.get("targets") or [],
                "activation_checked_at": activation.get("checked_at"),
                "evidence": [
                    f"activation notified; stored invalidation {float(level):.2f} crossed",
                    "original pre-committed level reported; no new strategy logic",
                ],
            }
        )
        return tap
    return None


def notification_text(card: dict[str, Any]) -> tuple[str, str]:
    state = card["state"]
    spot = card.get("spot")
    if state == "bull_invalidated":
        return "SharpEdge BULL thesis INVALIDATED", f"SPY {spot:.2f} | gate {card['invalidation']:.2f} lost | operator decision required"
    if state == "bear_invalidated":
        return "SharpEdge BEAR thesis INVALIDATED", f"SPY {spot:.2f} | VWAP {card['invalidation']:.2f} reclaimed | operator decision required"
    if state == "bull_activated":
        targets = " → ".join(f"{value:.2f}" for value in card["targets"])
        return "SharpEdge BULL card activated", f"SPY {spot:.2f} | hold > {card['invalidation']:.2f} | targets {targets} | operator decision required"
    if state == "bear_activated":
        targets = " → ".join(f"{value:.2f}" for value in card["targets"])
        return "SharpEdge BEAR card activated", f"SPY {spot:.2f} | fail < {card['invalidation']:.2f} | targets {targets} | operator decision required"
    if state == "bear_completed_no_chase":
        return "SharpEdge downside target completed", f"SPY {spot:.2f} | first bear target already passed; no-chase card"
    if state == "bull_completed_no_chase":
        return "SharpEdge upside target completed", f"SPY {spot:.2f} | confirmation arrived after target; no-chase card"
    if state == "bear_completed_no_chase_unplanned":
        return "SharpEdge downside move \u2014 no plan was published", f"SPY {spot:.2f} | price reached the first downside objective, but SharpEdge never issued an activation. Retrospective note, NOT a completed trade. Human decides."
    if state == "bull_completed_no_chase_unplanned":
        return "SharpEdge upside move \u2014 no plan was published", f"SPY {spot:.2f} | price reached the objective, but SharpEdge never issued an activation. Retrospective note, NOT a completed trade. Human decides."
    return "SharpEdge status", f"SPY {spot if isinstance(spot, (int, float)) else '--'} | {state}"


def discord_text(card: dict[str, Any]) -> str:
    title, content = notification_text(card)
    vol_line = f"{card.get('volatility_context') or 'vol unknown'}\n" if card.get("volatility_state") else ""
    evidence = card.get("evidence") or []
    if isinstance(evidence, list):
        evidence_text = "\n".join(f"- {item}" for item in evidence)
    else:
        evidence_text = "- conditional evidence packet available in local receipt"
    return (
        f" **{title}**\n"
        f"{content}\n\n"
        f"{vol_line}"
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

    Canonical since mission 5 (2026-12-30): ported from the Cards twin;
    both monitors now share trade_card_levels as single level source.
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
    hardcode that made every bare run re-judge tape against one stale session).
    The dispatcher always passes explicit values, so prod behavior is
    unchanged; only bare invocations gain derivation.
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
            state = load_state(state_path)
            notified = set(state.get("notified_states") or [])
            # receipts-before-claims: a *_completed_no_chase card is only honest if the
            # matching *_activated actually fired first. With no prior activation on
            # record, "target completed" is hindsight, not a trade -- relabel it truthfully.
            if card["state"] in ("bear_completed_no_chase", "bull_completed_no_chase"):
                activation = card["state"].replace("completed_no_chase", "activated")
                if activation not in notified:
                    card = {
                        **card,
                        "state": card["state"] + "_unplanned",
                        "reason": "completion detected with no prior activation on record -- retrospective note, not a completed trade",
                    }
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
            alert_states = {
                "bull_activated",
                "bear_activated",
                "bull_completed_no_chase",
                "bear_completed_no_chase",
                "bull_completed_no_chase_unplanned",
                "bear_completed_no_chase_unplanned",
                "bull_invalidated",
                "bear_invalidated",
            }
            # R2: thesis-death tap against the STORED activation level.
            # Notification-only: the evaluator card/state above is unchanged.
            tap = _invalidation_tap(card, state)
            alert_card = tap if tap is not None else card
            if alert_card["state"] in alert_states and alert_card["state"] not in notified:
                delivery = deliver(alert_card, args)
                notified.add(alert_card["state"])
                activations = dict(state.get("activations") or {})
                if alert_card["state"].endswith("_activated"):
                    direction = alert_card["state"].split("_", 1)[0]
                    activations[direction] = alert_card
                write_json(
                    state_path,
                    {
                        "notified_states": sorted(notified),
                        "activations": activations,
                        "last_notification": alert_card,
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
    out.add_argument("--date", default="")
    out.add_argument("--pdl", type=float, default=None)
    out.add_argument("--pdc", type=float, default=None)
    out.add_argument("--pdh", type=float, default=None)
    out.add_argument("--downside-intermediate", type=float, default=None)
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--notification-id", type=int, default=12042026)
    out.add_argument("--discord", action="store_true")
    out.add_argument("--state", default="")
    out.add_argument("--output", default="")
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
