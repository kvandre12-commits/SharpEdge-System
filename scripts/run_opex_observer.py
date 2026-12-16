#!/usr/bin/env python3
"""Collect and grade isolated Structural Expiry Observer cards."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accounting import ledger as accounting_ledger
from opex_observer.model import (
    ObservationClock,
    build_observation,
    grade_primary_outcome,
)
from opex_observer.source import fetch_chain
from opex_observer.storage import (
    atomic_write_json,
    atomic_write_text,
    render_card,
    write_immutable_json,
    write_immutable_raw,
)

NY = ZoneInfo("America/New_York")


def _date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD") from exc


def _aware_datetime(value: str) -> dt.datetime:
    try:
        parsed = dt.datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected ISO-8601 datetime") from exc
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("datetime must include a UTC offset")
    return parsed


def collect(args: argparse.Namespace) -> int:
    observed_at = args.observed_at or dt.datetime.now(NY)
    preliminary_clock = ObservationClock(
        observed_at=observed_at,
        oi_source_session=args.oi_source_session,
        received_at=dt.datetime.now(dt.UTC),
    )
    preliminary_clock.validate()

    raw, spot, book, source = fetch_chain(args.symbol, timeout=args.timeout)
    received_at = dt.datetime.fromisoformat(source["received_at"])
    clock = ObservationClock(
        observed_at=observed_at,
        oi_source_session=args.oi_source_session,
        received_at=received_at,
    )
    raw_path, raw_digest = write_immutable_raw(
        args.data_root,
        received_at.isoformat(),
        raw,
    )
    observation = build_observation(
        symbol=args.symbol,
        spot=spot,
        book=book,
        clock=clock,
        source={**source, "raw_receipt": str(raw_path)},
        raw_sha256=raw_digest,
    )
    archive_path = write_immutable_json(args.data_root, "observations", observation)
    accounting_ledger.append_entry(
        args.output_root,
        "opex_research",
        event_id=archive_path.stem,
        session_date=observation["observation"]["observation_session"],
        source_ref=str(archive_path),
        summary=(
            f"OPEX {observation['symbol']} exp {observation['expiration']['date']} "
            f"pin {observation['exposure'].get('candidate_pin')} "
            f"eligible={observation['observation']['primary_study_eligible']}"
        ),
        payload={"authority": "none", "research_only": True},
    )
    output_dir = args.output_root / "opex_observer"
    atomic_write_json(output_dir / "card_latest.json", observation)
    atomic_write_text(output_dir / "card_latest.txt", render_card(observation))
    print(render_card(observation), end="")
    print(f"Immutable observation: {archive_path}")
    print(f"Raw receipt: {raw_path}")
    return 0


def grade(args: argparse.Namespace) -> int:
    observation = json.loads(args.observation.read_text(encoding="utf-8"))
    graded = grade_primary_outcome(observation, args.official_close)
    archive_path = write_immutable_json(args.data_root, "outcomes", graded)
    output_dir = args.output_root / "opex_observer"
    atomic_write_json(output_dir / "outcome_latest.json", graded)
    print(f"Primary outcome: {graded['primary_outcome']['value_bps']:.2f} bps")
    print(f"Immutable outcome: {archive_path}")
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subcommands = root.add_subparsers(dest="command", required=True)

    collect_parser = subcommands.add_parser("collect", help="capture one immutable observation")
    collect_parser.add_argument("--symbol", default="SPY")
    collect_parser.add_argument("--oi-source-session", required=True, type=_date)
    collect_parser.add_argument("--observed-at", type=_aware_datetime)
    collect_parser.add_argument("--timeout", type=int, default=30)
    collect_parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    collect_parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    collect_parser.set_defaults(func=collect)

    grade_parser = subcommands.add_parser("grade", help="grade the frozen primary outcome")
    grade_parser.add_argument("observation", type=Path)
    grade_parser.add_argument("--official-close", required=True, type=float)
    grade_parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    grade_parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    grade_parser.set_defaults(func=grade)
    return root


def main() -> int:
    args = parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
