from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit"))
sys.path.insert(0, str(ROOT / "scripts"))

import bounce_adjudicator as adj
import watch_bounce_advisory as advisory

ET = ZoneInfo("America/New_York")
NOW = dt.datetime(2026, 12, 15, 10, 24, tzinfo=ET)
LEVELS = {"PDL": 697.33, "ORL": 697.52, "PDC": 697.43, "PDH": 711.64, "ORH": 701.89}


def bar(minute, o, h, l, c, v=1000):
    return (minute, float(o), float(h), float(l), float(c), int(v))


def flat_bars(n=40, start=702.0):
    return [bar(i, start, start + 0.1, start - 0.1, start) for i in range(n)]


def downside_bounce_bars():
    """Flat tape, sharp stab below PDL, snap-back reclaim, RSI-%B turn up."""
    bars = flat_bars(40)
    # capitulation: closes sliding through PDL, RSI collapsing
    for k, c in enumerate([697.0, 696.5, 696.0, 695.5, 695.0]):
        bars.append(bar(40 + k, c + 0.5, c + 0.5, c - 0.1, c, 5000))
    bars.append(bar(45, 695.0, 695.1, 694.0, 694.5, 9000))   # stab extreme
    bars.append(bar(46, 694.5, 696.0, 694.4, 695.8, 8000))   # snap-back begins
    bars.append(bar(47, 695.8, 697.6, 695.6, 697.5, 7000))   # reclaim close >= PDL
    bars.append(bar(48, 697.5, 698.2, 697.4, 698.0, 6000))
    return bars


def continuation_bars():
    """Same stab, but price keeps pressing new lows — no reclaim, no turn."""
    bars = flat_bars(40)
    for k, c in enumerate([697.0, 696.5, 696.0, 695.5, 695.0]):
        bars.append(bar(40 + k, c + 0.5, c + 0.5, c - 0.1, c, 5000))
    bars.append(bar(45, 695.0, 695.1, 694.0, 694.5, 9000))
    bars.append(bar(46, 694.5, 694.2, 693.5, 693.8, 9000))
    bars.append(bar(47, 693.8, 694.0, 693.0, 693.2, 9000))
    return bars


def test_bounce_confirmed_on_failed_acceptance():
    packet = adj.adjudicate(downside_bounce_bars(), LEVELS)
    assert packet["active"] is True
    assert packet["state"] == "bounce_confirmed"
    assert packet["bias"] == "CALLS"
    assert packet["price_reclaimed"] is True
    assert packet["rsi_pctb_extreme"] < packet["rsi_pctb"]


def test_continuation_does_not_confirm():
    packet = adj.adjudicate(continuation_bars(), LEVELS)
    assert packet["state"] != "bounce_confirmed"


def test_trivial_tap_is_not_a_stab():
    bars = flat_bars(40)
    bars.append(bar(40, 697.5, 697.6, 697.30, 697.45, 1000))  # 0.03 below PDL
    packet = adj.adjudicate(bars, LEVELS)
    assert packet["state"] in ("inactive", "no_failed_stab")


def test_decision_emits_advisory_only_event():
    event = advisory.bounce_decision(downside_bounce_bars(), LEVELS, observed_at=NOW)
    assert event is not None
    assert event["event"] == "bounce_watch"
    assert event["authority"] == "advisory_only"
    assert event["trade_card_effect"] == "none"
    assert event["canonical_trade_card_read"] is False
    assert event["canonical_trade_card_modified"] is False
    assert event["setup_bias"] == "CALLS"


def test_decision_silent_on_continuation():
    assert advisory.bounce_decision(continuation_bars(), LEVELS, observed_at=NOW) is None


def test_message_cannot_be_mistaken_for_trade_authority():
    event = advisory.bounce_decision(downside_bounce_bars(), LEVELS, observed_at=NOW)
    text = advisory.notification_text(event)
    assert "not a GO" in text
    assert "Shadow advisory only" in text
    assert "canonical trade-card authority is unchanged" in text


def test_run_once_dedupes_in_own_state(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    log = tmp_path / "log.jsonl"
    args = SimpleNamespace(state=str(state), log=str(log), discord=True, notification_id=2)
    monkeypatch.setattr(
        advisory, "fetch_yahoo_intraday_session_rows",
        lambda *a, **k: (downside_bounce_bars(), {}),
    )
    monkeypatch.setattr(advisory, "build_levels", lambda bars: LEVELS)
    with patch.object(advisory, "deliver", return_value={"channel": "test", "receipt": {}}):
        first = advisory.run_once(args, NOW)
        second = advisory.run_once(args, NOW + dt.timedelta(minutes=1))
    assert len(first) == 1
    assert second == []
    own = json.loads(state.read_text())
    assert len(own["notified_signatures"]) == 1
    assert len(log.read_text().splitlines()) == 1


def test_module_has_no_canonical_trade_card_path_or_import():
    source = (ROOT / "scripts" / "watch_bounce_advisory.py").read_text()
    assert "monitor_trade_card_activation" not in source
    assert "canonical-state" not in source
    assert "canonical_state" not in source
    adj_source = (ROOT / "cockpit" / "bounce_adjudicator.py").read_text()
    assert "trade_card" not in adj_source
