#!/usr/bin/env python3
"""Executable isolation guarantees for the VWAP-bull research lab.

Run: python3 -m pytest research/vwap_bull_retro/tests/test_isolation.py -q
These tests FAIL if the research lab ever (a) drifts the frozen spine, (b) pulls
the production webhook into the capture path, (c) writes outside the lab, (d)
leaks look-ahead, or (e) diverges Rule A from recorded production behaviour.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ET = ZoneInfo("America/New_York")
LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
SCRIPTS = ROOT / "scripts"
EXPECTED_SPINE_SHA256 = "352b87631905a8b9eb6a80669ea3638b1ce89c58e5857d6e2db85ee63479be7d"
FIXTURE = ROOT / "evidence" / "component-separation" / "market_tape_2026-12-14.json"

for p in (str(LAB), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_spine_frozen_byte_for_byte():
    assert _sha(SCRIPTS / "monitor_trade_card_activation.py") == EXPECTED_SPINE_SHA256


def test_capture_does_not_import_spine_or_webhook():
    # A fresh import of the capture module must not drag in the activation spine
    # or the production Discord webhook / its dependencies.
    for mod in ("monitor_trade_card_activation", "send_trade_card_to_discord",
                "capture_session_tape"):
        sys.modules.pop(mod, None)
    importlib.import_module("capture_session_tape")
    assert "send_trade_card_to_discord" not in sys.modules, "capture pulled in the production webhook"
    assert "monitor_trade_card_activation" not in sys.modules, "capture pulled in the spine"


def test_capture_writes_only_inside_lab(tmp_path):
    import capture_session_tape as cap
    # Snapshot mtimes of sensitive production files.
    sentinels = [
        SCRIPTS / "monitor_trade_card_activation.py",
        SCRIPTS / "send_trade_card_to_discord.py",
        ROOT / "data" / "market_discord" / "2026-12-16.json",
    ]
    before = {p: p.stat().st_mtime_ns for p in sentinels if p.exists()}
    # Offline-safe: no network in CI -> fetch returns error rows, capture still writes a tape.
    cap.capture(dt.date(2000, 1, 3), tmp_path)  # a Monday, arbitrary isolated date
    assert (tmp_path / "2000-01-03.tape.json").exists()
    assert (tmp_path / "2000-01-03.receipt.json").exists()
    after = {p: p.stat().st_mtime_ns for p in sentinels if p.exists()}
    assert before == after, "capture mutated a production file"


def test_evaluation_writes_only_inside_results(tmp_path):
    import evaluate_ab
    levels = {"pdl": 701.79, "pdc": 705.29, "pdh": 711.43, "downside_intermediate": 701.79}
    levels_path = tmp_path / "levels.json"
    levels_path.write_text(json.dumps(levels))
    out = tmp_path / "results"
    sentinel = SCRIPTS / "monitor_trade_card_activation.py"
    before = sentinel.stat().st_mtime_ns
    evaluate_ab.evaluate_session(FIXTURE, levels_path, out)
    assert (out / "2026-12-14.ab.json").exists()
    assert sentinel.stat().st_mtime_ns == before


def test_rule_a_matches_recorded_production():
    # Rule A on the 12-14 tape must reproduce the recorded production outcome:
    # a bear activation at 10:55:47 ET (see outputs/2026-12-14_trade_card_monitor_state.json).
    import evaluate_ab
    sources, tape = evaluate_ab.load_tape(FIXTURE)
    res = evaluate_ab.run_rule(
        __import__("monitor_trade_card_activation").evaluate, sources, dt.date(2026, 12, 14),
        pdl=701.79, pdc=705.29, pdh=711.43, downside_intermediate=701.79)
    bear = res["per_side"]["bear"]
    assert bear["activated"] is True
    assert bear["confirmation_time"].endswith("10:55:47-05:00")


def test_rule_b_bear_branch_identical_to_rule_a():
    # Rule B only changes the bull gate; the bear branch must be byte-identical.
    import evaluate_ab
    import monitor_trade_card_activation as canonical
    from replay_vwap_bull_variant import evaluate_vwap_bull
    sources, _ = evaluate_ab.load_tape(FIXTURE)
    kw = dict(pdl=701.79, pdc=705.29, pdh=711.43, downside_intermediate=701.79)
    a = evaluate_ab.run_rule(canonical.evaluate, sources, dt.date(2026, 12, 14), **kw)
    b = evaluate_ab.run_rule(evaluate_vwap_bull, sources, dt.date(2026, 12, 14), **kw)
    assert a["per_side"]["bear"]["confirmation_time"] == b["per_side"]["bear"]["confirmation_time"]
    assert a["per_side"]["bear"]["activated"] == b["per_side"]["bear"]["activated"]


def test_no_look_ahead_vwap_is_point_in_time():
    # Appending FUTURE bars (after `now`) must not change the packet computed AT `now`.
    import evaluate_ab
    sources, _ = evaluate_ab.load_tape(FIXTURE)
    now = dt.datetime(2026, 12, 14, 10, 0, 47, tzinfo=ET)
    spy = sources["SPY"]
    full = evaluate_ab.packet_at(spy, now)
    truncated_src = {**spy, "rows": [r for r in spy["rows"] if r["time"] <= now]}
    truncated = evaluate_ab.packet_at(truncated_src, now)
    assert full["vwap"] == truncated["vwap"], "future bars leaked into VWAP at now"
    assert full["last"] == truncated["last"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
