#!/usr/bin/env python3
"""Track the human trading plan for the day: bias, risk limits, key levels, objectives.

This is the operator-authored companion to ``build_daily_discord_card.py``. That
card is the machine's view (prior OHLC, FVGs, catalysts); this one is *yours* —
the levels you mean to watch and the objectives you keep losing track of mid
session. Nothing here fetches markets or touches a broker. You jot the plan,
tick things off during the day, and post a clean checklist to the same Discord
webhook the trade cards already use.

Everything is date-keyed under ``data/daily_objectives/<date>.json`` so the plan
survives a phone reboot and you can reopen it at any time with ``show``.

Examples
--------
    python -m scripts.daily_objectives plan --bias "long above 600" \
        --max-loss 2R --target 3R --max-trades 3
    python -m scripts.daily_objectives level SPY resistance 605 --note "gap fill"
    python -m scripts.daily_objectives obj "Wait for the 10:00 range"
    python -m scripts.daily_objectives done 1        # tick objective #1
    python -m scripts.daily_objectives hit 2         # level #2 was reached
    python -m scripts.daily_objectives show
    python -m scripts.daily_objectives post          # push checklist to Discord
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.send_trade_card_to_discord import send as send_discord  # noqa: E402

ET = ZoneInfo("America/New_York")
SCHEMA = "sharpedge.daily_objectives.v1"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "daily_objectives"
LEVEL_KINDS = ("support", "resistance", "pivot", "target", "stop", "trigger")
DOCTRINE = "Plan the trade, trade the plan. Levels are context, not permission. Human decides."


# --------------------------------------------------------------------------- #
# Time + storage helpers
# --------------------------------------------------------------------------- #
def today_et(now: str | None = None) -> dt.date:
    """Return the trading date in US/Eastern, or an explicit ISO override."""
    if now:
        return dt.date.fromisoformat(now)
    return dt.datetime.now(ET).date()


def plan_path(output_dir: Path, date: dt.date) -> Path:
    return output_dir / f"{date.isoformat()}.json"


def empty_plan(date: dt.date) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "date": date.isoformat(),
        "bias": "",
        "limits": {"max_loss": "", "target": "", "max_trades": None},
        "levels": [],
        "objectives": [],
        "updated_at": None,
    }


def load_plan(output_dir: Path, date: dt.date) -> dict[str, Any]:
    path = plan_path(output_dir, date)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return empty_plan(date)


def save_plan(output_dir: Path, plan: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    plan["updated_at"] = dt.datetime.now(ET).isoformat()
    path = plan_path(output_dir, dt.date.fromisoformat(plan["date"]))
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Mutations (pure where possible — they take and return the plan dict)
# --------------------------------------------------------------------------- #
def set_plan_header(plan: dict[str, Any], *, bias: str | None, max_loss: str | None,
                    target: str | None, max_trades: int | None) -> dict[str, Any]:
    if bias is not None:
        plan["bias"] = bias.strip()
    if max_loss is not None:
        plan["limits"]["max_loss"] = max_loss.strip()
    if target is not None:
        plan["limits"]["target"] = target.strip()
    if max_trades is not None:
        plan["limits"]["max_trades"] = max_trades
    return plan


def add_level(plan: dict[str, Any], symbol: str, kind: str, price: float,
              note: str = "") -> dict[str, Any]:
    kind = kind.lower().strip()
    if kind not in LEVEL_KINDS:
        raise ValueError(f"level kind must be one of {', '.join(LEVEL_KINDS)}")
    plan["levels"].append({
        "symbol": symbol.upper().strip(),
        "kind": kind,
        "price": float(price),
        "note": note.strip(),
        "hit": False,
    })
    return plan


def add_objective(plan: dict[str, Any], text: str) -> dict[str, Any]:
    plan["objectives"].append({"text": text.strip(), "done": False})
    return plan


def _flip(items: list[dict[str, Any]], index: int, field: str, value: bool, label: str) -> None:
    if not 1 <= index <= len(items):
        raise IndexError(f"no {label} #{index} (have {len(items)})")
    items[index - 1][field] = value


def mark_objective(plan: dict[str, Any], index: int, done: bool = True) -> dict[str, Any]:
    _flip(plan["objectives"], index, "done", done, "objective")
    return plan


def mark_level(plan: dict[str, Any], index: int, hit: bool = True) -> dict[str, Any]:
    _flip(plan["levels"], index, "hit", hit, "level")
    return plan


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _box(done: bool) -> str:
    return "[x]" if done else "[ ]"


def _limits_line(limits: dict[str, Any]) -> str:
    parts = []
    if limits.get("max_loss"):
        parts.append(f"max loss {limits['max_loss']}")
    if limits.get("target"):
        parts.append(f"target {limits['target']}")
    if limits.get("max_trades") is not None:
        parts.append(f"max trades {limits['max_trades']}")
    return " · ".join(parts) if parts else "not set"


def render(plan: dict[str, Any]) -> str:
    lines = [f"**SharpEdge daily objectives — {plan['date']}**", ""]
    lines.append(f"**Bias:** {plan['bias'] or 'not set'}")
    lines.append(f"**Risk:** {_limits_line(plan['limits'])}")

    lines.append("")
    lines.append("**Key levels:**")
    if plan["levels"]:
        for i, lvl in enumerate(plan["levels"], 1):
            note = f" — {lvl['note']}" if lvl["note"] else ""
            lines.append(f"{i}. {_box(lvl['hit'])} {lvl['symbol']} {lvl['kind']} {lvl['price']:.2f}{note}")
    else:
        lines.append("_none yet_")

    lines.append("")
    lines.append("**Objectives:**")
    if plan["objectives"]:
        for i, obj in enumerate(plan["objectives"], 1):
            lines.append(f"{i}. {_box(obj['done'])} {obj['text']}")
    else:
        lines.append("_none yet_")

    done = sum(1 for o in plan["objectives"] if o["done"])
    if plan["objectives"]:
        lines.append("")
        lines.append(f"**Progress:** {done}/{len(plan['objectives'])} objectives done")

    lines.extend(["", f"**Discipline:** {DOCTRINE}", "Operator-authored plan — no broker action."])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Discord posting (idempotent via a date-keyed receipt)
# --------------------------------------------------------------------------- #
def receipt_path(output_dir: Path, date: dt.date) -> Path:
    return output_dir / f"{date.isoformat()}.discord.json"


def post_plan(output_dir: Path, plan: dict[str, Any], *, again: bool = False) -> dict[str, Any]:
    date = dt.date.fromisoformat(plan["date"])
    rpath = receipt_path(output_dir, date)
    message = render(plan)
    if rpath.is_file() and not again:
        return {"result": "already_posted", "receipt_path": str(rpath),
                "hint": "use --again to repost the updated plan"}
    receipt = send_discord(message)
    output_dir.mkdir(parents=True, exist_ok=True)
    rpath.write_text(
        json.dumps({"sent_at": dt.datetime.now(ET).isoformat(), "discord": receipt}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"result": "posted", "receipt_path": str(rpath)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", help="ISO trading date override (defaults to today in US/Eastern)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="set bias and risk limits for the day")
    p_plan.add_argument("--bias")
    p_plan.add_argument("--max-loss")
    p_plan.add_argument("--target")
    p_plan.add_argument("--max-trades", type=int)

    p_level = sub.add_parser("level", help="add a key level to watch")
    p_level.add_argument("symbol")
    p_level.add_argument("kind", choices=LEVEL_KINDS)
    p_level.add_argument("price", type=float)
    p_level.add_argument("--note", default="")

    p_obj = sub.add_parser("obj", help="add an objective for the day")
    p_obj.add_argument("text")

    p_done = sub.add_parser("done", help="tick an objective (1-based index)")
    p_done.add_argument("index", type=int)
    p_done.add_argument("--undo", action="store_true")

    p_hit = sub.add_parser("hit", help="mark a level as reached (1-based index)")
    p_hit.add_argument("index", type=int)
    p_hit.add_argument("--undo", action="store_true")

    sub.add_parser("show", help="print the current plan")
    sub.add_parser("clear", help="delete today's plan")

    p_post = sub.add_parser("post", help="post the checklist to Discord")
    p_post.add_argument("--again", action="store_true", help="repost even if already sent today")

    return parser


def dispatch(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    date = today_et(args.date)
    plan = load_plan(output_dir, date)
    command = args.command

    if command == "plan":
        set_plan_header(plan, bias=args.bias, max_loss=args.max_loss,
                        target=args.target, max_trades=args.max_trades)
        save_plan(output_dir, plan)
        return {"result": "plan_updated", "plan": plan}

    if command == "level":
        add_level(plan, args.symbol, args.kind, args.price, args.note)
        save_plan(output_dir, plan)
        return {"result": "level_added", "count": len(plan["levels"])}

    if command == "obj":
        add_objective(plan, args.text)
        save_plan(output_dir, plan)
        return {"result": "objective_added", "count": len(plan["objectives"])}

    if command == "done":
        mark_objective(plan, args.index, done=not args.undo)
        save_plan(output_dir, plan)
        return {"result": "objective_marked", "index": args.index, "done": not args.undo}

    if command == "hit":
        mark_level(plan, args.index, hit=not args.undo)
        save_plan(output_dir, plan)
        return {"result": "level_marked", "index": args.index, "hit": not args.undo}

    if command == "show":
        return {"result": "show", "message": render(plan)}

    if command == "clear":
        path = plan_path(output_dir, date)
        existed = path.is_file()
        path.unlink(missing_ok=True)
        return {"result": "cleared" if existed else "nothing_to_clear", "path": str(path)}

    if command == "post":
        return post_plan(output_dir, plan, again=args.again)

    raise ValueError(f"unknown command {command!r}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, IndexError) as exc:
        print(json.dumps({"result": "error", "reason": str(exc)}))
        return 1
    if result.get("message") and args.command in {"show"}:
        print(result["message"])
    else:
        print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
