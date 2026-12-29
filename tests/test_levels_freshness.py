#!/usr/bin/env python3
"""Tests for the read-only prior-session level freshness guard."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

from scripts.check_levels_freshness import build_result, compare_levels, prior_session_ohlc


def test_fresh_exact_match():
    card = {"pdh": 698.62, "pdl": 687.76, "pdc": 696.15}
    truth = {"date": "2026-12-16", "high": 698.62, "low": 687.76, "close": 696.15}
    result = compare_levels(card, truth)
    assert result["verdict"] == "FRESH"
    assert all(check["match"] for check in result["checks"])


def test_stale_mismatch():
    card = {"pdh": 711.64, "pdl": 697.33, "pdc": 697.43}
    truth = {"date": "2026-12-15", "high": 701.89, "low": 688.45, "close": 688.57}
    result = compare_levels(card, truth)
    assert result["verdict"] == "STALE"
    assert not any(check["match"] for check in result["checks"])


def test_one_cent_tolerance():
    card = {"pdh": 698.629, "pdl": 687.751, "pdc": 696.159}
    truth = {"date": "2026-12-16", "high": 698.62, "low": 687.76, "close": 696.15}
    assert compare_levels(card, truth)["verdict"] == "FRESH"


def test_prior_session_is_latest_date_before_today(tmp_path: Path):
    db = tmp_path / "truth.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE bars_daily(date TEXT, symbol TEXT, open REAL, high REAL, low REAL, close REAL)")
    con.executemany("INSERT INTO bars_daily VALUES(?,?,?,?,?,?)", [
        ("2026-12-14", "SPY", 707.55, 711.64, 697.33, 697.43),
        ("2026-12-15", "SPY", 701.15, 701.89, 688.45, 688.57),
        ("2026-12-16", "SPY", 691.90, 698.62, 687.76, 696.15),
    ])
    con.commit()
    con.close()
    assert prior_session_ohlc(db, dt.date(2026, 12, 17))["date"] == "2026-12-16"
    assert prior_session_ohlc(db, dt.date(2026, 12, 16))["date"] == "2026-12-15"


def test_build_result_missing_card_is_unverified(tmp_path: Path):
    result = build_result(dt.date(2026, 12, 17), card_dir=tmp_path, db_path=tmp_path / "missing.db")
    assert result["verdict"] == "UNVERIFIED"
