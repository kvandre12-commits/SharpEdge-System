"""Tests for decision_receipts.load_recent_receipts (bounded tail reader).

The loader must reproduce the historical whole-file semantics exactly:
blank/whitespace lines, invalid JSON, and non-dict JSON are skipped;
order is preserved; the result is the last ``limit`` valid dicts.
"""
from __future__ import annotations

import json
from pathlib import Path

import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cockpit"))

from decision_receipts import load_recent_receipts  # noqa: E402


def _reference(path: Path, limit: int) -> list[dict]:
    """Historical whole-file implementation, verbatim semantics."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows[-limit:]


@pytest.fixture()
def frozen(tmp_path: Path) -> Path:
    lines = [
        "",
        "   ",
        "not json at all",
        "[1,2,3]",
        '"just a string"',
        '{"broken": }',
    ]
    for i in range(2000):
        lines.append(
            json.dumps({"n": i, "ts": f"2026-12-29T{i % 24:02d}:00:00", "permission": i % 100})
        )
    lines.append('{"n": 9999, "ts": "2026-12-29T23:59:00", "permission": 42}')
    lines.append("")
    lines.append("garbage tail line")
    path = tmp_path / "receipts.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("limit", [20, 1500, 10_000, 1, -1, -7])
def test_matches_historical_semantics(frozen: Path, limit: int) -> None:
    assert load_recent_receipts(frozen, limit) == _reference(frozen, limit)


def test_zero_limit_is_empty_by_design(frozen: Path) -> None:
    # Historical rows[-0:] == rows[0:] (all rows) is a slicing quirk no caller
    # intends; the loader specializes limit==0 -> []. Pinned explicitly.
    assert load_recent_receipts(frozen, 0) == []


def test_tail_order_and_last_valid(frozen: Path) -> None:
    rows = load_recent_receipts(frozen, 20)
    assert rows[-1]["n"] == 9999
    assert [r["n"] for r in rows] == [*range(1981, 2000), 9999]


def test_missing_and_empty(tmp_path: Path) -> None:
    assert load_recent_receipts(tmp_path / "nope.jsonl", 20) == []
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_recent_receipts(empty, 20) == []


def test_tiny_file(tmp_path: Path) -> None:
    path = tmp_path / "tiny.jsonl"
    path.write_text('{"a":1}\nbad\n{"a":2}\n', encoding="utf-8")
    assert load_recent_receipts(path, 20) == [{"a": 1}, {"a": 2}]


def test_no_trailing_newline(tmp_path: Path) -> None:
    path = tmp_path / "nonl.jsonl"
    path.write_bytes(b'{"a":1}\n{"a":2}')
    assert load_recent_receipts(path, 20) == [{"a": 1}, {"a": 2}]
    assert load_recent_receipts(path, 1) == [{"a": 2}]


def test_invalid_utf8_line_skipped(tmp_path: Path) -> None:
    path = tmp_path / "badutf.jsonl"
    path.write_bytes(b'{"a":1}\n\xff\xfe garbage\n{"a":2}\n')
    assert load_recent_receipts(path, 20) == [{"a": 1}, {"a": 2}]


def test_long_lines_crossing_chunks(tmp_path: Path) -> None:
    # Lines far larger than the 64KiB scan chunk must still parse whole
    # (partial-line carry), and results must match the reference exactly.
    path = tmp_path / "long.jsonl"
    rows = [{"n": i, "blob": "x" * 200_000} for i in range(5)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    for limit in (1, 3, 20):
        assert load_recent_receipts(path, limit) == _reference(path, limit)
