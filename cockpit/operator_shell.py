"""Professional local operator shell for SharpEdge and NERV surfaces."""

from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _parse_time(value: Any) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC)


def _age_label(value: Any, *, now: dt.datetime) -> tuple[str, float | None]:
    parsed = _parse_time(value)
    if parsed is None:
        return "unknown", None
    minutes = max((now - parsed).total_seconds() / 60, 0.0)
    if minutes < 1:
        return "now", minutes
    if minutes < 60:
        return f"{minutes:.0f}m", minutes
    if minutes < 1440:
        return f"{minutes / 60:.1f}h", minutes
    return f"{minutes / 1440:.1f}d", minutes


def _number(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def build_operator_status(root: Path, *, now: dt.datetime | None = None) -> dict[str, Any]:
    """Build the small truth packet polled by the static operator shell."""
    now = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    signal = _read_json(root / "outputs/signal.json")
    nerv = _read_json(root / "outputs/nerv_cockpit_standard/nerv_options_snapshot.json")
    permission = signal.get("trade_permission") or {}
    freshness = signal.get("source_freshness") or {}
    price_source = freshness.get("price") or {}
    live_quote = freshness.get("live_quote") or {}
    options_source = freshness.get("options") or {}
    nerv_summary = nerv.get("summary") or {}
    price_time = price_source.get("last_bar_utc") or price_source.get("regular_market_time_utc")
    price_age, price_minutes = _age_label(price_time, now=now)
    nerv_time = nerv_summary.get("fetch_timestamp")
    nerv_age, nerv_minutes = _age_label(nerv_time, now=now)
    gate = str(permission.get("trade_gate") or "BLOCK").upper()
    bias = str(permission.get("bias") or "NEUTRAL").upper()
    setup = permission.get("setup_conviction") or {}
    quote_count = int(nerv_summary.get("quote_count") or 0)
    nerv_errors = int(nerv_summary.get("error_count") or 0)
    options_available = bool(options_source.get("available", True))
    stale_price = price_minutes is None or price_minutes > 20
    stale_nerv = nerv_minutes is None or nerv_minutes > 15
    health = "GOOD"
    health_notes: list[str] = []
    if stale_price:
        health_notes.append("price stale")
    if stale_nerv:
        health_notes.append("NERV stale")
    if nerv_errors:
        health_notes.append(f"NERV errors {nerv_errors}")
    if not options_available:
        health_notes.append("CBOE offline")
    if quote_count == 0:
        health_notes.append("no option quotes")
    if health_notes:
        health = "DEGRADED"
    return {
        "schema": "sharpedge.operator_status.v1",
        "generated_at": now.isoformat(),
        "gate": gate,
        "gate_tone": "go" if gate in {"ALLOW", "TRADE"} else "wait" if gate == "WAIT" else "block",
        "permission_score": permission.get("trade_permission_score"),
        "bias": bias,
        "setup": setup.get("setup_tag") or signal.get("primary_setup") or "NO SETUP",
        "spot": _number(signal.get("display_spot") or signal.get("spot")),
        "day_change": _number(signal.get("day_chg")),
        "market_status": str(live_quote.get("market_status") or price_source.get("market_state") or "UNKNOWN"),
        "price_provider": str(live_quote.get("provider") or price_source.get("provider") or "unknown"),
        "price_age": price_age,
        "price_stale": stale_price,
        "nerv_quotes": quote_count,
        "nerv_errors": nerv_errors,
        "nerv_age": nerv_age,
        "nerv_stale": stale_nerv,
        "nerv_mode": str(nerv_summary.get("data_mode") or "unavailable"),
        "options_available": options_available,
        "options_provider": str(options_source.get("provider") or "cboe"),
        "health": health,
        "health_notes": health_notes,
    }


def write_operator_status(root: Path, path: Path) -> dict[str, Any]:
    status = build_operator_status(root)
    path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return status


def render_operator_shell(status: dict[str, Any], *, poll_seconds: int = 5) -> str:
    """Render a mobile-first shell around existing trusted detail surfaces."""
    initial = json.dumps(status, separators=(",", ":")).replace("</", "<\\/")
    safe_poll = max(int(poll_seconds), 2) * 1000
    return f"""<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">
<meta name=\"theme-color\" content=\"#071019\">
<title>SharpEdge Live Desk</title>
<style>
:root{{--bg:#05090d;--panel:#0a121b;--raised:#101b27;--line:#203044;--text:#edf4fb;--muted:#8fa2b6;--cyan:#54d2e8;--green:#46d38a;--amber:#f0bb55;--red:#f26670;--shadow:0 18px 50px #0008}}
*{{box-sizing:border-box}}html,body{{margin:0;height:100%;overflow:hidden;background:var(--bg);color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,sans-serif}}
body{{display:grid;grid-template-rows:auto 1fr auto}}button,a{{font:inherit}}.top{{z-index:5;background:#071019f2;border-bottom:1px solid var(--line);backdrop-filter:blur(18px)}}
.topline{{min-height:58px;display:flex;align-items:center;gap:16px;padding:8px clamp(12px,2vw,24px)}}.brand{{display:flex;align-items:center;gap:10px;min-width:max-content}}.mark{{width:28px;height:28px;border:1px solid #54d2e866;border-radius:8px;display:grid;place-items:center;color:var(--cyan);font-weight:900;box-shadow:0 0 25px #54d2e822}}.brand b{{font-size:14px;letter-spacing:.12em;text-transform:uppercase}}.brand small{{display:block;color:var(--muted);font-size:10px;letter-spacing:.1em}}
.metrics{{display:flex;align-items:stretch;gap:6px;overflow-x:auto;scrollbar-width:none;flex:1}}.metric{{min-width:104px;padding:7px 10px;border:1px solid #1a2a3b;border-radius:9px;background:#0b151f}}.metric span{{display:block;color:var(--muted);font-size:9px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}}.metric strong{{display:block;margin-top:2px;font-size:14px;white-space:nowrap}}.metric em{{font-style:normal;color:var(--muted);font-size:10px}}
.gate{{min-width:118px;border-color:#f2667055}}.gate strong{{font-size:18px;letter-spacing:.08em}}.gate.go{{border-color:#46d38a66;background:#0b211a}}.gate.go strong{{color:var(--green)}}.gate.wait{{border-color:#f0bb5566;background:#241c0c}}.gate.wait strong{{color:var(--amber)}}.gate.block strong{{color:var(--red)}}.health.good strong{{color:var(--green)}}.health.degraded strong{{color:var(--amber)}}
.workspace{{position:relative;min-height:0}}.view{{position:absolute;inset:0;display:none;gap:1px;background:var(--line)}}.view.active{{display:grid}}.view.split{{grid-template-columns:minmax(0,2fr) minmax(350px,1fr)}}.view.single{{grid-template-columns:1fr}}iframe{{width:100%;height:100%;border:0;background:var(--panel)}}
.nav{{z-index:6;display:flex;justify-content:center;gap:6px;padding:8px max(12px,env(safe-area-inset-right)) calc(8px + env(safe-area-inset-bottom));border-top:1px solid var(--line);background:#071019f2;backdrop-filter:blur(18px)}}.nav button,.nav a{{border:1px solid transparent;border-radius:9px;background:transparent;color:var(--muted);padding:8px 14px;text-decoration:none;font-size:12px;font-weight:700;cursor:pointer}}.nav button:hover,.nav button.active{{color:var(--text);border-color:#29415a;background:var(--raised)}}.nav button.active{{box-shadow:inset 0 -2px var(--cyan)}}.nav a{{margin-left:8px;color:var(--cyan)}}
.dot{{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:6px;background:var(--amber);box-shadow:0 0 10px currentColor}}.dot.good{{background:var(--green)}}.dot.block{{background:var(--red)}}
@media(max-width:820px){{.topline{{display:block;padding:8px 10px}}.brand{{margin:0 0 8px 3px}}.metrics{{padding-bottom:2px}}.metric{{min-width:96px}}.view.split{{grid-template-columns:1fr;grid-template-rows:58% 42%}}.nav{{justify-content:flex-start;overflow-x:auto}}.nav button,.nav a{{padding:8px 11px;white-space:nowrap}}}}
</style>
</head>
<body>
<header class=\"top\"><div class=\"topline\">
<div class=\"brand\"><div class=\"mark\">SE</div><div><b>SharpEdge</b><small>Live decision desk</small></div></div>
<div class=\"metrics\">
<div id=\"gateCard\" class=\"metric gate\"><span>Trade gate</span><strong id=\"gate\">—</strong><em id=\"permission\">score —</em></div>
<div class=\"metric\"><span>SPY</span><strong id=\"spot\">—</strong><em id=\"market\">—</em></div>
<div class=\"metric\"><span>Bias</span><strong id=\"bias\">—</strong><em id=\"setup\">—</em></div>
<div class=\"metric\"><span>Price</span><strong id=\"priceAge\">—</strong><em id=\"priceProvider\">—</em></div>
<div class=\"metric\"><span>NERV</span><strong id=\"quotes\">—</strong><em id=\"nervAge\">—</em></div>
<div id=\"healthCard\" class=\"metric health\"><span>Data health</span><strong id=\"health\">—</strong><em id=\"healthNotes\">—</em></div>
</div></div></header>
<main class=\"workspace\">
<section id=\"splitView\" class=\"view split\"><iframe src=\"cockpit.html\" title=\"SharpEdge cockpit\"></iframe><iframe src=\"regime_nerv_panel.html\" title=\"NERV options evidence\"></iframe></section>
<section id=\"chartView\" class=\"view single\"><iframe src=\"cockpit.html\" title=\"SharpEdge chart and market read\"></iframe></section>
<section id=\"optionsView\" class=\"view single\"><iframe src=\"regime_nerv_panel.html\" title=\"NERV options evidence\"></iframe></section>
<section id=\"decisionView\" class=\"view single\"><iframe src=\"operator_decision_card.html\" title=\"Operator decision card\"></iframe></section>
</main>
<nav class=\"nav\" aria-label=\"Desk views\"><button data-view=\"split\">Command</button><button data-view=\"chart\">Chart</button><button data-view=\"options\">Options</button><button data-view=\"decision\">Decision</button><a href=\"operator_surface.html\">Deep dive ↗</a></nav>
<script>
const INITIAL={initial};const VIEWS=['split','chart','options','decision'];
function text(id,value){{document.getElementById(id).textContent=value??'—'}}
function paint(s){{text('gate',s.gate);text('permission','score '+(s.permission_score??'—'));text('spot','$'+s.spot);text('market',s.market_status);text('bias',s.bias);text('setup',s.setup);text('priceAge',s.price_stale?'STALE '+s.price_age:s.price_age);text('priceProvider',s.price_provider);text('quotes',Number(s.nerv_quotes||0).toLocaleString()+' quotes');text('nervAge',(s.nerv_stale?'STALE ':'')+s.nerv_age);text('health',s.health);text('healthNotes',(s.health_notes||[]).join(' · ')||'all feeds nominal');const gate=document.getElementById('gateCard');gate.className='metric gate '+s.gate_tone;const health=document.getElementById('healthCard');health.className='metric health '+String(s.health).toLowerCase()}}
function show(name){{name=VIEWS.includes(name)?name:'split';localStorage.setItem('sharpedge.desk.view',name);for(const view of VIEWS){{document.getElementById(view+'View').classList.toggle('active',view===name);document.querySelector('[data-view="'+view+'"]').classList.toggle('active',view===name)}}}}
for(const button of document.querySelectorAll('[data-view]'))button.addEventListener('click',()=>show(button.dataset.view));
async function poll(){{try{{const r=await fetch('operator_status.json?t='+Date.now(),{{cache:'no-store'}});if(r.ok)paint(await r.json())}}catch(_error){{text('health','OFFLINE');text('healthNotes','status poll failed')}}}}
paint(INITIAL);show(localStorage.getItem('sharpedge.desk.view'));setInterval(poll,{safe_poll});poll();
</script>
</body></html>"""
