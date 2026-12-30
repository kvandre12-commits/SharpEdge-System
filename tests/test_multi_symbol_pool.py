"""Tests for the multi-symbol breakout pooling helpers."""

from __future__ import annotations

import csv
import sqlite3

from scripts.run_multi_symbol_breakouts import (
    rows_in_test_window,
    symbols_with_grades,
    write_pooled,
)


def test_rows_in_test_window_counts_on_or_after_boundary():
    rows = [
        {"date": "2025-12-31"},
        {"date": "2026-01-01"},
        {"date": "2026-06-15"},
    ]
    assert rows_in_test_window(rows, "2026-01-01") == 2


def test_symbols_with_grades_is_bars_and_features_intersection(tmp_path):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE bars_daily (symbol TEXT)")
    con.execute("CREATE TABLE features_daily (symbol TEXT)")
    con.executemany(
        "INSERT INTO bars_daily VALUES (?)", [("SPY",), ("WMT",), ("NVDA",)]
    )
    con.executemany(
        "INSERT INTO features_daily VALUES (?)", [("SPY",), ("WMT",)]
    )
    con.commit()
    con.close()
    # NVDA has bars but no grade -> excluded. Result sorted.
    assert symbols_with_grades(str(db)) == ["SPY", "WMT"]


def test_symbols_with_grades_tolerates_missing_features_table(tmp_path):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE bars_daily (symbol TEXT)")
    con.execute("INSERT INTO bars_daily VALUES ('SPY')")
    con.commit()
    con.close()
    assert symbols_with_grades(str(db)) == []


def test_write_pooled_roundtrip(tmp_path):
    rows = [
        {"date": "2026-01-02", "ret": "0.001", "symbol": "SPY"},
        {"date": "2026-01-03", "ret": "-0.002", "symbol": "WMT"},
    ]
    out = tmp_path / "pooled.csv"
    write_pooled(rows, str(out))
    back = list(csv.DictReader(open(out)))
    assert len(back) == 2
    assert back[0]["symbol"] == "SPY" and back[1]["symbol"] == "WMT"


def test_write_pooled_empty_is_safe(tmp_path):
    out = tmp_path / "empty.csv"
    write_pooled([], str(out))
    assert out.read_text() == ""
