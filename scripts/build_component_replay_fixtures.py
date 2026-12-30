#!/usr/bin/env python3
"""Build the pinned 2026-12-14 component-replay fixtures.

This is a provenance/evidence tool, not runtime trading logic. It copies the
verbatim contiguous permission-receipt lines and canonical state, captures the
session market tape once, and writes a manifest whose hashes strict replay
verifies before accepting the evidence.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor_trade_card_activation as canonical

ET = canonical.ET


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_permission_lines(
    source: Path, session: str, *, through: str | None = None
) -> list[tuple[int, dict[str, Any], bytes]]:
    selected = []
    with source.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if session.encode() not in line:
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if str(value.get("ts") or "").startswith(session) and (through is None or str(value["ts"]) <= through):
                selected.append((number, value, line))
    if not selected:
        raise RuntimeError(f"no permission receipts found for {session}")
    numbers = [entry[0] for entry in selected]
    if numbers != list(range(numbers[0], numbers[-1] + 1)):
        raise RuntimeError("permission receipts are not one contiguous source range")
    if any(not entry[2].endswith(b"\n") for entry in selected):
        raise RuntimeError("permission fixture lines must preserve newline termination")
    return selected


def capture_market_tape(session: dt.date) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "sharpedge.market_tape_fixture.v1",
        "session": str(session),
        "timezone": "America/New_York",
        "source": "Yahoo chart 1m includePrePost captured read-only for offline replay",
        "symbols": {},
    }
    for symbol in canonical.SYMBOLS:
        source = canonical.fetch_symbol(symbol)
        rows = []
        for row in source["rows"]:
            if row["time"].date() == session:
                rows.append({
                    "time": row["time"].astimezone(ET).isoformat(timespec="seconds"),
                    "high": row["high"],
                    "low": row["low"],
                    "close": row["close"],
                    "volume": row["volume"],
                })
        payload["symbols"][symbol] = {
            "symbol": symbol,
            "previous_close": source["previous_close"],
            "rows": rows,
        }
    return payload


def build(args: argparse.Namespace) -> dict[str, Any]:
    session = args.session
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    permission_source = Path(args.permission_receipts)
    selected = extract_permission_lines(permission_source, session, through=args.through)
    permission_path = outdir / f"permission_receipts_{session}.jsonl"
    with permission_path.open("wb") as stream:
        for _, _, line in selected:
            stream.write(line)

    canonical_source = Path(args.canonical_receipt_state)
    canonical_path = outdir / f"canonical_receipt_state_{session}.json"
    canonical_path.write_bytes(canonical_source.read_bytes())

    tape_path = outdir / f"market_tape_{session}.json"
    tape = capture_market_tape(dt.date.fromisoformat(session))
    with tape_path.open("w", encoding="utf-8") as stream:
        json.dump(tape, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")

    joined = b"".join(entry[2] for entry in selected)
    manifest = {
        "schema": "sharpedge.component_replay_fixture_manifest.v1",
        "session": session,
        "permission_receipts": {
            "source_path": args.permission_receipts,
            "source_current_sha256": file_sha256(permission_source),
            "fixture_path": permission_path.name,
            "fixture_sha256": file_sha256(permission_path),
            "count": len(selected),
            "source_line_start": selected[0][0],
            "source_line_end": selected[-1][0],
            "joined_raw_lines_sha256": sha256_bytes(joined),
            "line_sha256": [sha256_bytes(entry[2]) for entry in selected],
            "timestamps": [entry[1]["ts"] for entry in selected],
            "note": (
                "Verbatim contiguous session lines extracted by timestamp; live source "
                "file may append later lines, so source_current_sha256 is provenance at "
                "extraction time, while fixture hash and joined-line hash are acceptance pins."
            ),
        },
        "canonical_receipt_state": {
            "source_path": args.canonical_receipt_state,
            "fixture_path": canonical_path.name,
            "sha256": file_sha256(canonical_path),
        },
        "market_tape": {
            "fixture_path": tape_path.name,
            "sha256": file_sha256(tape_path),
            "symbols": list(canonical.SYMBOLS),
            "capture_note": (
                "Read-only Yahoo 1m includePrePost capture serialized with sorted keys "
                "and second timestamps; replay acceptance must use this pinned file, not a live fetch."
            ),
        },
    }
    manifest_path = outdir / f"fixture_manifest_{session}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--session", default="2026-12-14")
    out.add_argument("--permission-receipts", required=True)
    out.add_argument("--canonical-receipt-state", required=True)
    out.add_argument("--output-dir", required=True)
    out.add_argument(
        "--through",
        help="optional inclusive ISO timestamp boundary; fixes the evidence window against later appends",
    )
    return out


def main() -> None:
    args = parser().parse_args()
    manifest = build(args)
    print(json.dumps({
        "session": manifest["session"],
        "permission_count": manifest["permission_receipts"]["count"],
        "permission_fixture_sha256": manifest["permission_receipts"]["fixture_sha256"],
        "canonical_fixture_sha256": manifest["canonical_receipt_state"]["sha256"],
        "market_tape_sha256": manifest["market_tape"]["sha256"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
