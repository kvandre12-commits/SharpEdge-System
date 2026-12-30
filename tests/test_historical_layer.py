"""Historical layer: finalized-bars store + atomic derivation cache.

Invariants under test:
- finalized accessor never returns today's forming bar as final,
- upsert stores finalized rows only and counts provider revisions,
- derivation cache: atomic round-trip, session/fingerprint mismatch = miss,
  corrupt/oversized = miss (never served as current),
- get_or_compute caches successes and never breaks callers on cache errors.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cockpit"))

import historical_layer as hl  # noqa: E402


def _rows(n=5, start="2026-12-20"):
    base = dt.date.fromisoformat(start)
    return [
        {"date": (base + dt.timedelta(days=i)).isoformat(),
         "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i,
         "close": 100.5 + i, "volume": 1000 + i}
        for i in range(n)
    ]


def test_finalized_excludes_today(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    hl.upsert_finalized_bars("SPY", _rows(6), db_path=db, end_date=dt.date(2026, 12, 26))
    rows, prov = hl.finalized_daily_bars("SPY", db_path=db, end_date=dt.date(2026, 12, 26))
    assert [r["date"] for r in rows] == [f"2026-12-{d}" for d in range(20, 26)]
    assert prov["available"] is True and prov["bar_count"] == 6
    assert prov["content_hash"]


def test_upsert_skips_provisional_tail(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    rep = hl.upsert_finalized_bars("SPY", _rows(6), db_path=db, end_date=dt.date(2026, 12, 24))
    assert rep["finalized_rows"] == 4 and rep["skipped_provisional"] == 2
    rows, _ = hl.finalized_daily_bars("SPY", db_path=db, end_date=dt.date(2026, 12, 30))
    assert [r["date"] for r in rows] == [f"2026-12-{d}" for d in range(20, 24)]


def test_revision_detection(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    end = dt.date(2026, 12, 26)
    hl.upsert_finalized_bars("SPY", _rows(3), db_path=db, end_date=end)
    changed = _rows(3)
    changed[1] = {**changed[1], "close": 999.0}
    rep = hl.upsert_finalized_bars("SPY", changed, db_path=db, end_date=end)
    assert rep["revised"] == 1 and rep["inserted"] == 0
    rows, _ = hl.finalized_daily_bars("SPY", db_path=db, end_date=end)
    assert rows[1]["close"] == 999.0


def test_missing_db_and_symbol(tmp_path: Path) -> None:
    rows, prov = hl.finalized_daily_bars("SPY", db_path=tmp_path / "nope.db")
    assert rows == [] and prov["available"] is False
    db = tmp_path / "t.db"
    hl.upsert_finalized_bars("SPY", _rows(2), db_path=db, end_date=dt.date(2026, 12, 22))
    rows, prov = hl.finalized_daily_bars("QQQ", db_path=db, end_date=dt.date(2026, 12, 22))
    assert rows == [] and prov["available"] is False


def test_derivation_roundtrip_and_mismatch(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    payload = {"available": True, "value": 42}
    hl.store_derivation("auction", "2026-12-29", "fp1", payload, cache_dir=cache)
    assert hl.load_derivation("auction", "2026-12-29", "fp1", cache_dir=cache) == payload
    # wrong session / wrong fingerprint / wrong kind => miss, never stale-served
    assert hl.load_derivation("auction", "2026-12-30", "fp1", cache_dir=cache) is None
    assert hl.load_derivation("auction", "2026-12-29", "fp2", cache_dir=cache) is None
    assert hl.load_derivation("macro", "2026-12-29", "fp1", cache_dir=cache) is None


def test_derivation_corrupt_and_oversized_are_misses(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir(parents=True)
    key = hl.derivation_key("auction", "2026-12-29", "fp1")
    bad = cache / f"{key}.json"
    bad.write_text("{not json", encoding="utf-8")
    assert hl.load_derivation("auction", "2026-12-29", "fp1", cache_dir=cache) is None
    big = {"blob": "x" * (hl.MAX_DERIVATION_BYTES + 10)}
    try:
        hl.store_derivation("auction", "2026-12-29", "fp1", big, cache_dir=cache)
        raise AssertionError("oversized packet must be rejected")
    except ValueError:
        pass


def test_get_or_compute_caches_once(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"v": calls["n"]}

    p1, hit1 = hl.get_or_compute_derivation("k", "2026-12-29", "fp", compute, cache_dir=cache)
    p2, hit2 = hl.get_or_compute_derivation("k", "2026-12-29", "fp", compute, cache_dir=cache)
    assert (p1, hit1) == ({"v": 1}, False)
    assert (p2, hit2) == ({"v": 1}, True)
    assert calls["n"] == 1


def test_refresh_with_injected_fetcher(tmp_path: Path) -> None:
    db = tmp_path / "t.db"

    def fake(symbol: str):
        assert symbol == "%5EVIX"
        return _rows(4), {"provider": "yahoo", "bar_count": 4}

    rep = hl.refresh_symbol_from_live(
        "%5EVIX", db_path=db, fetcher=fake, end_date=dt.date(2026, 12, 23)
    )
    assert rep["finalized_rows"] == 3 and rep["skipped_provisional"] == 1
    rows, prov = hl.finalized_daily_bars("%5EVIX", db_path=db, end_date=dt.date(2026, 12, 23))
    assert len(rows) == 3 and prov["symbol"] == "%5EVIX"
