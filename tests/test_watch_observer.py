from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from watch_observer import ledger, notify
from watch_observer.observer import SCHEMA, observe

ET = ZoneInfo("America/New_York")
NOW = dt.datetime(2026, 12, 16, 10, 0, tzinfo=ET)


def signal(
    *,
    ts: str = "2026-12-16T09:55:00-05:00",
    tag: str = "DOWNSIDE EXHAUSTION",
    score: float = 68,
    gate: str = "EMERGING",
    bias: str = "CALLS",
    fresh: str = "fresh_actionable_setup",
    trade_gate: str = "BLOCK",
    trade_bias: str = "NEUTRAL",
    spot: float = 689.08,
):
    return {
        "ts": ts,
        "spot": spot,
        "vwap": 690.0,
        "vs_vwap": -0.24,
        "trade_permission": {
            "trade_gate": trade_gate,
            "bias": trade_bias,
            "setup_conviction": {
                "setup_tag": tag,
                "setup_conviction_score": score,
                "setup_gate": gate,
                "bias": bias,
                "reason": "at day lows + momentum fading",
                "fresh_setup_evidence": {"status": fresh},
            },
        },
    }


def test_fires_bull_on_fresh_emerging_calls():
    obs = observe(signal(), NOW)
    assert obs["state"] == "watch_emerging_bull"
    assert obs["authority"] == "none"
    assert obs["research_only"] is True
    assert obs["schema"] == SCHEMA


def test_fires_bear_on_puts():
    obs = observe(signal(tag="UPSIDE EXHAUSTION", bias="PUTS"), NOW)
    assert obs["state"] == "watch_emerging_bear"
    assert obs["direction"] == "bear"


def test_monolith_permit_does_not_suppress_watch():
    # Architectural contract: neither system gates the other. A PERMIT/GO
    # monolith gate must NOT suppress an independent WATCH observation; it is
    # recorded only as context.
    obs = observe(signal(trade_gate="PERMIT", trade_bias="PUTS"), NOW)
    assert obs["state"] == "watch_emerging_bull"
    assert obs["monolith_context"]["trade_gate"] == "PERMIT"
    assert "context only" in obs["monolith_context"]["note"]

    obs_go = observe(signal(trade_gate="GO", trade_bias="CALLS"), NOW)
    assert obs_go["state"] == "watch_emerging_bull"


def test_stale_signal_skips():
    assert observe(signal(ts="2026-12-16T09:30:00-05:00"), NOW)["state"] == "watch_skip"


def test_future_signal_skips():
    assert observe(signal(ts="2026-12-16T10:30:00-05:00"), NOW)["state"] == "watch_skip"


def test_below_conviction_floor_skips():
    assert observe(signal(score=59), NOW)["state"] == "watch_skip"


def test_non_emerging_gate_skips():
    assert observe(signal(gate="ACTIONABLE"), NOW)["state"] == "watch_skip"


def test_not_fresh_skips():
    assert observe(signal(fresh="stale"), NOW)["state"] == "watch_skip"


def test_missing_and_malformed_signal_skip():
    assert observe(None, NOW)["state"] == "watch_skip"
    assert observe({}, NOW)["state"] == "watch_skip"
    assert observe({"ts": "not-a-date"}, NOW)["state"] == "watch_skip"


def test_signature_is_stable_and_score_independent():
    a = observe(signal(score=68), NOW)["signature"]
    b = observe(signal(score=74), NOW)["signature"]
    assert a == b  # one setup per session, not one per score tick
    assert a == "2026-12-16:watch_emerging_bull:DOWNSIDE EXHAUSTION:bull"


def test_dedup_blocks_second_notification(tmp_path: Path):
    state_path = tmp_path / "state.json"
    obs = observe(signal(), NOW)
    sig = obs["signature"]
    assert ledger.already_notified(ledger.load_state(state_path), sig) is False
    state = ledger.record_notified(ledger.load_state(state_path), sig, obs, {"channel": "termux"})
    ledger.save_state(state_path, state)
    assert ledger.already_notified(ledger.load_state(state_path), sig) is True


def test_ledger_appends_jsonl(tmp_path: Path):
    path = tmp_path / "watch_observer" / "ledger.jsonl"
    ledger.append_ledger(path, {"a": 1})
    ledger.append_ledger(path, {"b": 2})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": 2}]


def test_webhook_is_isolated_from_activation(tmp_path: Path, monkeypatch):
    # Must never fall back to the activation spine's webhook.
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord/ACTIVATION")
    monkeypatch.delenv("WATCH_DISCORD_WEBHOOK_URL", raising=False)
    missing = tmp_path / "watch_webhook_url"
    assert notify.resolve_watch_webhook(webhook_file=missing) == ""

    monkeypatch.setenv("WATCH_DISCORD_WEBHOOK_URL", "https://discord/WATCH")
    assert notify.resolve_watch_webhook() == "https://discord/WATCH"


def test_deliver_uses_discord_when_webhook_present(monkeypatch):
    sent = {}

    def fake_post(webhook, content, **kwargs):
        sent["webhook"] = webhook
        sent["content"] = content
        return {"id": "42"}

    monkeypatch.setattr(notify, "post_discord", fake_post)
    receipt = notify.deliver(observe(signal(), NOW), use_discord=True, notification_id=1, webhook="https://discord/WATCH")
    assert receipt["channel"] == "discord"
    assert sent["webhook"] == "https://discord/WATCH"
    assert "WATCH (not a GO)" in sent["content"]
    assert "Does not gate or activate any trade." in sent["content"]


def test_deliver_falls_back_to_termux_without_webhook(monkeypatch):
    calls = {}
    monkeypatch.setattr(notify, "termux_notify", lambda title, body, nid: calls.update(title=title, body=body))
    receipt = notify.deliver(observe(signal(), NOW), use_discord=True, notification_id=9, webhook="")
    assert receipt["channel"] == "termux"
    assert "WATCH (not a GO)" in calls["title"]
