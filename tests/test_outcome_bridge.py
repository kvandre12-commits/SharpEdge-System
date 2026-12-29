from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import episode_ledger as ledger  # noqa: E402
import outcome_bridge as bridge  # noqa: E402

ET = ZoneInfo("America/New_York")
DATE = dt.date(2026, 12, 11)


def _minute(hour: int, minute_: int, close: float):
    return {"time": dt.datetime(2026, 12, 11, hour, minute_, tzinfo=ET),
            "close": close, "high": close, "low": close, "volume": 100}


def _seed_episode(db: Path, *, state: str = "bear_activated", spot: float = 705.29):
    card = {
        "checked_at": "2026-12-11T10:00:00-05:00", "state": state, "spot": spot,
        "reason": "test", "evidence": ["x"], "targets": [701.79],
        "invalidation": 709.0, "bull_gate": 711.0, "gap_target": 705.29,
        "upper_target": 711.43, "downside_intermediate": 701.79,
    }
    rows = [_minute(10, 0, spot)]
    out = ledger.record_and_settle(db, card, rows, rows[-1]["time"])
    return out["episode_id"]


def test_parse_option_fill_scores_confident():
    text = ("SPY Dec 11 705 PUT\nBought to open\nAvg price $1.20\n"
            "Sold Dec 11 realized loss -$24.00")
    # OCC loose form needs CALL/PUT keyword order; exercise OCC compact too:
    text2 = "SPY261211P00705000 Buy to Open Avg Price $1.20 Realized P&L -$24.00 Dec 11, 2026 10:15 AM"
    p = bridge.parse_ocr_text(text2, fallback_date=DATE)
    assert p["kind"] == "option"
    assert p["action"] == "buy"
    assert p["direction_hint"] == "bear"  # bought put => bearish
    assert p["entry_price"] == 1.20
    assert p["realized_pnl"] == -24.00
    assert p["confidence"] >= bridge.MIN_CONFIDENT_SCORE


def test_parse_never_extracts_account_like_numbers():
    text = "Account ••••4821 Balance $12,340.55 Available $9,999.99"
    p = bridge.parse_ocr_text(text, fallback_date=DATE)
    assert p["contract_symbol"] is None
    assert p["entry_price"] is None
    assert p["realized_pnl"] is None
    assert p["confidence"] < bridge.MIN_CONFIDENT_SCORE


def test_scan_stages_ambiguous_and_never_applies_without_apply(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ep = _seed_episode(db)
    shot = tmp_path / "Screenshot_20261211_101500_Robinhood.jpg"
    shot.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-body")
    text = "SPY261211P00705000 Buy to Open Avg Price $1.20 Dec 11, 2026 10:15 AM"

    orig_ocr = bridge.ocr_image
    bridge.ocr_image = lambda p: (text, "ok")  # type: ignore[misc]
    orig_discover = bridge.discover_shots
    bridge.discover_shots = lambda extra=None: [shot]  # type: ignore[misc]
    try:
        review = tmp_path / "review.json"
        state = tmp_path / "state.json"
        # Dry-run first: confident + single episode, but apply=False => staged.
        out = bridge.scan(db_path=db, review_path=review, state_path=state, apply=False)
        assert out["applied"] == []
        assert len(out["staged"]) == 1
        idx = out["staged"][0]["idx"]
        # Human confirm writes the operator action, recorded as human.
        confirmed = bridge.confirm_staged(
            idx, action="took", entry_price=1.20, episode_id=ep, db_path=db, review_path=review)
        assert confirmed["episode_id"] == ep
        with sqlite3.connect(db) as con:
            row = con.execute(
                "SELECT action, contract_symbol, entry_price, notes FROM episode_operator_actions"
            ).fetchone()
        assert row[0] == "buy_to_open"
        assert row[2] == 1.20
        assert "human_confirmed" in row[3]
        # Idempotence: rescan sees the hash, stages nothing new.
        out2 = bridge.scan(db_path=db, review_path=review, state_path=state, apply=False)
        assert out2["staged"] == [] and out2["applied"] == []
    finally:
        bridge.ocr_image = orig_ocr  # type: ignore[misc]
        bridge.discover_shots = orig_discover  # type: ignore[misc]


def test_unreadable_placeholder_is_not_staged_or_seen(tmp_path: Path):
    db = tmp_path / "ledger.db"
    _seed_episode(db)
    shot = tmp_path / "Screenshot_20261211_101500_Robinhood.jpg"
    shot.write_bytes(b"\x00" * 4096)  # Android scoped-storage placeholder head

    orig_discover = bridge.discover_shots
    bridge.discover_shots = lambda extra=None: [shot]  # type: ignore[misc]
    try:
        review = tmp_path / "review.json"
        state = tmp_path / "state.json"
        out = bridge.scan(db_path=db, review_path=review, state_path=state, apply=False)
        assert out["unreadable"] == [str(shot)]
        assert out["staged"] == [] and out["applied"] == []
        # Not marked seen: a later real copy can still be picked up.
        import json as _json
        assert _json.loads(state.read_text())["seen_hashes"] == {}
    finally:
        bridge.discover_shots = orig_discover  # type: ignore[misc]


def test_report_renders_episodes_and_empty_actions(tmp_path: Path):
    db = tmp_path / "ledger.db"
    _seed_episode(db)
    with ledger.connect(db) as con:
        text = bridge.build_report(con, days=30)
    assert "ep#" in text
    assert "none yet" in text
    assert "not your P&L" in text


def test_chart_screen_is_nonfill_and_capped():
    # Kurtis's common shot: SPY chart header + OHLC block. Not an outcome.
    text = (
        "SPY $727.13\nOpen $720.59 Close $717.48\nHigh $721.18 Low $717.36\n"
        "Volume 484,761 Change -0.43%\nAbout SPDR S&P 500 ETF Trust\nDec 9, 2026 6:02 PM"
    )
    p = bridge.parse_ocr_text(text, fallback_date=dt.date(2026, 12, 9))
    assert p["screen_type"] == "chart"
    assert p["is_fill_candidate"] is False
    assert p["confidence"] <= 0.25


def test_position_spread_screen_parses_without_claiming_realized():
    # Today's real shot shape: held SPY put debit spread + day return.
    text = (
        "SPY 702/ $701 Puts\n12/15 - 1 Debit Spread\n"
        "$28.75 (57.29%) Today\nBuying power $52.93\nDec 14, 2026"
    )
    p = bridge.parse_ocr_text(text, fallback_date=dt.date(2026, 12, 14))
    assert p["screen_type"] == "position"
    assert p["kind"] == "option"
    assert p["direction_hint"] == "bear"  # long puts spread => BEAR
    assert p["realized_pnl"] is None  # account day P&L must never claim realized
    assert p["account_day_usd"] == 28.75  # account header, captured AS account context
    assert p["is_fill_candidate"] is True


def test_account_day_header_alone_does_not_make_position():
    # "$28.75 (57.29%) Today" is the account header on EVERY Robinhood
    # screen (incl. charts) -- a chart + header is still just a chart.
    text = (
        "$28.75 (57.29%) Today\nSPY $727.13\nOpen $720.59 Close $717.48\n"
        "High $721.18 Low $717.36\nAbout SPDR S&P 500 ETF Trust\nDec 11, 2026"
    )
    p = bridge.parse_ocr_text(text, fallback_date=DATE)
    assert p["screen_type"] == "chart"
    assert p["is_fill_candidate"] is False


def test_pending_order_screen_carries_limit_price():
    text = "Pending Orders\nSPY $702 / $701 Puts $0.46 Limit\nDec 14, 2026"
    p = bridge.parse_ocr_text(text, fallback_date=dt.date(2026, 12, 14))
    assert p["screen_type"] == "pending_order"
    assert p["entry_price"] == 0.46


def test_impossible_ocr_date_never_crashes():
    # "Dec 0" shows up in price noise; parser must fall back, not raise.
    p = bridge.parse_ocr_text("SPY261211P00705000 Buy to Open Avg Price $1.20 Dec 0",
                              fallback_date=DATE)
    assert p["fill_date"] == DATE.isoformat()
    assert p["entry_price"] == 1.20


def test_email_drop_requires_robinhood_and_parses():
    assert bridge.parse_robinhood_email_text("Your statement is ready") is None
    text = "Robinhood order update: SPY261211P00705000 Buy to Open $1.20 Dec 11, 2026"
    p = bridge.parse_robinhood_email_text(text)
    assert p is not None and p["source"] == "robinhood_email_drop"
    assert p["entry_price"] == 1.20
