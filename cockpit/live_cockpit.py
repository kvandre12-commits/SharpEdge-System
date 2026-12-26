"""Live cockpit feed: the whole operation as it unfolds (2026-12-26).

``refresh_live_feed()`` snapshots workers/jobs/graph/store into
``outputs/unified_runtime_live.json`` + renders
``outputs/unified_runtime_live.html`` (auto-refreshing). Call it before,
during (progress callback), and after a run — or standalone anytime.
The cockpit is a VIEW over spool + catalog state, never a second
source of truth: every number here is re-derivable from the fabric.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import virtual_compute as vc
from .sharpedge_paths import outputs_dir
from .storage_interface import list_assets
from .unified_runtime import discovered_agents, runtime_status

__all__ = ["refresh_live_feed", "read_live_feed"]


def _esc(s) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def live_snapshot(events: list[dict] | None = None) -> dict:
    base = runtime_status()
    jobs = []
    for j in vc.list_jobs()[-12:]:
        r = j.get("result") or {}
        jobs.append({
            "job_id": j["job_id"], "kind": j.get("kind"), "title": j.get("title"),
            "status": j["status"],
            "verified": r.get("verified"),  # True/False/None — completion != proof
            "summary": (r.get("summary") or r.get("error") or "")[:140],
            "worker_id": r.get("worker_id"),
            "output_handle": r.get("output_handle"),
            "seconds": r.get("seconds"),
            "claimed_by": (j.get("claim") or {}).get("worker_id"),
        })
    assets = list_assets()
    return {
        **base,
        "jobs_detail": jobs,
        "agents": [{"name": a["name"], "model": a["model"]} for a in discovered_agents()],
        "assets_recent": [
            {"handle": a.handle, "tier": a.tier, "files": a.files,
             "archive_bytes": a.archive_bytes}
            for a in assets[-8:]
        ],
        "events": (events or [])[-20:],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "epoch": time.time(),
    }


def refresh_live_feed(events: list[dict] | None = None) -> dict:
    snap = live_snapshot(events)
    out_json = outputs_dir() / "unified_runtime_live.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(snap, indent=2))

    job_rows = "".join(
        f"<tr><td>{_esc(j['job_id'])}</td><td>{_esc(j['kind'])}</td>"
        f"<td><b>{_esc(j['status'])}</b></td>"
        f"<td>{'VERIFIED' if j.get('verified') is True else ('NOT VERIFIED' if j.get('verified') is False else '—')}</td>"
        f"<td>{_esc(j['summary'])}</td>"
        f"<td>{_esc(j['output_handle'] or j['claimed_by'] or '—')}</td></tr>"
        for j in snap["jobs_detail"])
    asset_rows = "".join(
        f"<li>{_esc(a['handle'])} <small>({a['tier']}, {a['files']} files, "
        f"{a['archive_bytes']/1e6:.1f}MB)</small></li>"
        for a in snap["assets_recent"])
    event_rows = "".join(
        f"<li>[{_esc(e.get('status'))}] {_esc(e.get('node'))}: {_esc(e.get('summary'))}</li>"
        for e in snap["events"]) or "<li>(no graph events yet)</li>"

    html = f"""<!doctype html><meta charset=utf-8>
<meta http-equiv=refresh content=5>
<title>SharpEdge Unified Runtime — LIVE</title>
<style>body{{font-family:monospace;background:#0b0e14;color:#d6deeb;margin:16px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #26304a;padding:4px 8px}}
b{{color:#7ee787}} h1{{font-size:18px}} h2{{font-size:14px;color:#79b8ff}}</style>
<h1> SharpEdge Unified Runtime — LIVE command center</h1>
<p>Workers: {snap['workers']} · Jobs: {json.dumps(snap['jobs']['by_status'])}
 · Throughput: {snap['jobs']['throughput_per_min']}/min
 · Avg job: {snap['jobs']['avg_job_seconds']}s · Assets: {snap['assets_total'] if 'assets_total' in snap else len(snap['assets_recent'])}+
 · {snap['generated_at']}</p>
<h2>Jobs (latest 12)</h2>
<table><tr><th>job</th><th>kind</th><th>status</th><th>summary</th><th>artifact / worker</th></tr>
{job_rows}</table>
<h2>Graph events</h2><ul>{event_rows}</ul>
<h2>Recent se:// assets</h2><ul>{asset_rows}</ul>
<h2>Lanes</h2><ul>{''.join(f"<li><b>{_esc(l['lane'])}</b> {json.dumps(l)[:140]}</li>" for l in snap['lanes'])}</ul>
<p><small>phone = command center · workers = compute · refresh 5s · feed: unified_runtime_live.json</small></p>"""
    (outputs_dir() / "unified_runtime_live.html").write_text(html)
    return snap


def read_live_feed() -> dict | None:
    f = outputs_dir() / "unified_runtime_live.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
