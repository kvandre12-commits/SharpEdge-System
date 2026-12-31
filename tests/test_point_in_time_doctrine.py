"""Permanent regression suite: point-in-time + missing-data doctrine.

Two invariants (Quant Forge doctrine):
1. Provisional bars never persist as finalized history.
   Ingest during market hours must exclude today's unfinished candle.
2. Unknown outcomes remain unknown.
   The final row's forward label (next-day expansion) has no future yet;
   it must be NULL, never coerced to 0. The label is a research target
   only and must never surface as a live predictor input.
"""
from __future__ import annotations

import sqlite3
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import ingest_spy_daily
from scripts.build_features_spy_daily import build_features


def _daily_frame(n: int = 130) -> pd.DataFrame:
    start = date(2026, 1, 5)
    rows = []
    price = 500.0
    for i in range(n):
        d = start + timedelta(days=i)
        rows.append({
            "date": d.isoformat(), "symbol": "SPY", "open": price, "high": price * 1.01,
            "low": price * 0.99, "close": price * 1.002, "volume": 1000 + i,
        })
        price *= 1.001
    return pd.DataFrame(rows)


def _yf_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Shape a plain frame like yfinance: DatetimeIndex + OHLCV columns."""
    out = df.set_index(pd.to_datetime(df["date"])).drop(columns=["date", "symbol"])
    out.index.name = "Date"
    return out


class TestPointInTimeIngest(unittest.TestCase):
    def test_fetch_daily_excludes_today_provisional_bar(self) -> None:
        df = _daily_frame()
        today = date.today()
        df.loc[len(df)] = {"date": today.isoformat(), "symbol": "SPY", "open": 1,
                           "high": 1, "low": 1, "close": 1, "volume": 1}
        with patch.object(ingest_spy_daily.yf, "download", return_value=_yf_frame(df)):
            out = ingest_spy_daily.fetch_daily(period="2y")
        self.assertNotIn(today.isoformat(), set(out["date"]))
        self.assertTrue((out["date"] < today.isoformat()).all())

    def test_completed_sessions_still_ingest(self) -> None:
        df = _daily_frame()
        with patch.object(ingest_spy_daily.yf, "download", return_value=_yf_frame(df)):
            out = ingest_spy_daily.fetch_daily(period="2y")
        self.assertEqual(len(out), len(df))


class TestUnknownLabelStaysUnknown(unittest.TestCase):
    def _features(self) -> pd.DataFrame:
        return build_features(_daily_frame(), None)

    def test_last_row_label_is_nan_not_zero(self) -> None:
        feats = self._features()
        last = feats.iloc[-1]
        self.assertTrue(
            pd.isna(last["label_next_day_expansion"]),
            "final row label must be NaN/NULL (unknown), not 0",
        )

    def test_second_to_last_label_is_known(self) -> None:
        feats = self._features()
        val = feats.iloc[-2]["label_next_day_expansion"]
        self.assertFalse(pd.isna(val), "second-to-last row has a next day; label must be known")

    def test_label_never_used_as_predictor(self) -> None:
        """The forward label must not feed permission/trade logic."""
        src = Path("scripts/build_features_spy_daily.py").read_text()
        # permission components are cluster/trigger/compression only
        self.assertNotIn("label_next_day_expansion\"] >= 0.30", src)
        self.assertNotIn("label_next_day_expansion\"] ==", src.split("trade_permission")[0].split("permission_strength")[-1])


class TestPersistedTruthIsPointInTime(unittest.TestCase):
    """DB-level: no row dated today in bars_daily, last features label NULL."""

    def test_no_provisional_today_rows(self) -> None:
        db = Path("data/spy_truth.db")
        if not db.exists():
            self.skipTest("truth DB not present in this environment")
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            today = date.today().isoformat()
            n = con.execute(
                "SELECT COUNT(*) FROM bars_daily WHERE date >= ?", (today,)
            ).fetchone()[0]
            self.assertEqual(n, 0, "provisional today bar persisted in bars_daily")
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
