"""Model-driven objective planning over existing inference providers.

Planner chain (first reachable wins, always reported):
  1. OpenRouter (OPENROUTER_API_KEY) — default model from agent config
     (sharpedge-nemotron) or SHARPEDGE_PLANNER_MODEL override.
  2. OpenAI (OPENAI_API_KEY) — gpt-4o-mini.
  3. Gemini (GEMINI_API_KEY) — gemini-2.0-flash.
  4. Deterministic keyword decomposition (cockpit.unified_runtime) —
     the honest fallback: the runtime NEVER comes up empty-handed,
     and every result records which planner actually ran.

The model receives a capability menu built from LIVE discovery
(workers, tools, engines, assets, agents) and must answer with a
strict JSON task graph (validated against cockpit.task_graph before
anything executes; invalid output -> keyword fallback, loudly).
Stdlib-only HTTP (urllib) — no new dependencies.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from . import unified_runtime as ur
from .storage_interface import list_assets
from .task_graph import TaskGraph, TaskNode, validate_graph

__all__ = ["discover_menu", "plan_with_model", "plan_objective", "PlannerResult"]

PLANNER_TIMEOUT = 90


class PlannerResult:
    def __init__(self, graph: TaskGraph, planner: str, detail: str = ""):
        self.graph = graph
        self.planner = planner      # e.g. "model:nvidia/nemotron-...:openrouter" | "keyword"
        self.detail = detail

    def __repr__(self):
        return f"PlannerResult(planner={self.planner!r}, nodes={len(self.graph.nodes)})"


def discover_menu() -> dict:
    """Self-discovery: everything a planner (model or human) may use."""
    res = ur.discover_resources()
    assets = list_assets()
    return {
        "workers": res["workers"],
        "tools": res["tools"],
        "blackforge_present": res["blackforge_present"],
        "agents": [a["name"] for a in ur.discovered_agents()],
        "asset_count": len(assets),
        "assets_sample": [a.handle for a in assets[:8]],
        "workload_kinds": sorted({*ur.vc.HANDLERS.keys()}),
        "capabilities_vocabulary": [
            "python", "math-verify", "research", "render", "compile",
            "gpu-render", "lean",
        ],
    }


_SYSTEM = """You are the SharpEdge Unified Runtime planner. Given an objective and a capability menu, output ONE JSON object: {"nodes":[...]}.
Each node: {"id": string, "kind": string, "title": string, "payload": object, "needs": object, "inputs": [...], "depends_on": [...]}.
kind must be one of the workload_kinds in the menu. Use depends_on for ordering and inputs with {"from_node": "<id>", "member": "<relpath>"} to consume an upstream node's published se:// artifact (that is how nodes continue each other's work). needs: {"capabilities": [...], "gpu": bool} — capabilities vocabulary is EXACTLY: python, math-verify, research, render, compile, gpu-render, lean, github-actions (never invent capability names like blackforge-bench).
Payloads: python/research need {"code": "..."} (research: {"tasks":[{"id","code"}]}); render needs {"scene","width","height","seed"}; math-verify needs {"checks":[...]} where each check is EITHER {"type":"eval","expr":"<python math expr>","expected":<number>,"tol":<number>} OR {"type":"member_sha256","handle":"<se://...>","member":"<relpath>","expected_sha256":"<64hex>"} — no other check types exist; compile needs {"code": rust source, "run": true}; blackforge-bench/probe/render take {} or width/height/frames/max_frames. Keep graphs small (2-6 nodes), parallel where independent. Output ONLY JSON, no prose."""


def _menu_text(objective: str, menu: dict) -> str:
    slim = {
        "workers": menu["workers"],
        "tools": menu["tools"],
        "workload_kinds": menu["workload_kinds"],
        "capabilities_vocabulary": menu["capabilities_vocabulary"],
        "blackforge_present": menu["blackforge_present"],
        "asset_count": menu["asset_count"],
        "assets_sample": menu["assets_sample"],
    }
    return f"Objective: {objective}\nCapability menu:\n{json.dumps(slim, indent=1)[:6000]}"


def _post_json(url: str, body: dict, headers: dict, timeout: int = PLANNER_TIMEOUT) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _extract_json(text: str) -> dict:
    """Find the LAST parseable JSON object containing a nodes array.

    Reasoning models narrate with braces before answering; the greedy
    first-match grabs prose. Scan candidate spans from the end.
    """
    starts = [m.start() for m in re.finditer(r"\{", text)]
    last_err: Exception | None = None
    for s in reversed(starts):
        for e in range(len(text), s, -1):
            if text[e - 1] != "}":
                continue
            try:
                obj = json.loads(text[s:e])
            except ValueError as exc:
                last_err = exc
                continue
            if isinstance(obj, dict) and "nodes" in obj:
                return obj
            break  # parsed but wrong shape; try earlier start
    raise ValueError(f"no graph JSON object in reply ({last_err})")


def _try_openrouter(objective: str, menu: dict) -> tuple[TaskGraph, str]:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("no OPENROUTER_API_KEY")
    model_id = os.getenv("SHARPEDGE_PLANNER_MODEL", "nvidia/nemotron-3.5-lightning:free")
    data = _post_json(
        "https://openrouter.ai/api/v1/chat/completions",
        {"model": model_id,
         "messages": [{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": _menu_text(objective, menu)}],
         "temperature": 0.2, "max_tokens": 4000},  # reasoning models burn tokens pre-content
        {"Authorization": f"Bearer {key}"})
    msg = data["choices"][0].get("message") or {}
    text = msg.get("content") or msg.get("reasoning") or ""
    if not text:
        raise ValueError("empty model reply (content+reasoning both null)")
    return _graph_from_reply(objective, _extract_json(text)), f"model:{model_id}:openrouter"


def _try_openai(objective: str, menu: dict) -> tuple[TaskGraph, str]:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("no OPENAI_API_KEY")
    model_id = os.getenv("SHARPEDGE_PLANNER_MODEL_OPENAI", "gpt-4o-mini")
    data = _post_json(
        "https://api.openai.com/v1/chat/completions",
        {"model": model_id,
         "messages": [{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": _menu_text(objective, menu)}],
         "temperature": 0.2, "max_tokens": 4000},
        {"Authorization": f"Bearer {key}"})
    msg = data["choices"][0].get("message") or {}
    text = msg.get("content") or msg.get("reasoning") or ""
    if not text:
        raise ValueError("empty model reply")
    return _graph_from_reply(objective, _extract_json(text)), f"model:{model_id}:openai"


def _try_gemini(objective: str, menu: dict) -> tuple[TaskGraph, str]:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("no GEMINI_API_KEY")
    model_id = os.getenv("SHARPEDGE_PLANNER_MODEL_GEMINI", "gemini-2.0-flash")
    data = _post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={key}",
        {"contents": [{"parts": [{"text": _SYSTEM + "\n\n" + _menu_text(objective, menu)}]}],
         "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4000}},
        {})
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _graph_from_reply(objective, _extract_json(text)), f"model:{model_id}:gemini"


def _graph_from_reply(objective: str, obj: dict) -> TaskGraph:
    raw_nodes = obj.get("nodes") or []
    if not raw_nodes or len(raw_nodes) > 12:
        raise ValueError(f"planner returned {len(raw_nodes)} nodes (want 1..12)")
    kinds = set(ur.vc.HANDLERS.keys())
    nodes = []
    for i, rn in enumerate(raw_nodes):
        kind = rn.get("kind", "python")
        if kind not in kinds:
            kind = "python"  # never invent engines; degrade honestly
        nodes.append(TaskNode(
            id=str(rn.get("id") or f"n{i+1}"), kind=kind,
            title=str(rn.get("title") or kind),
            payload=rn.get("payload") or {}, needs=rn.get("needs") or {},
            inputs=rn.get("inputs") or [], depends_on=rn.get("depends_on") or [],
        ))
    graph = TaskGraph(objective=objective, nodes=nodes)
    errs = validate_graph(graph)
    if errs:
        raise ValueError("invalid graph: " + "; ".join(errs))
    return graph


def _keyword_graph(objective: str) -> TaskGraph:
    plan = ur.decompose(objective)
    nodes = []
    for i, s in enumerate(plan.steps):
        nodes.append(TaskNode(id=f"k{i+1}", kind=s.kind, title=s.title,
                              payload=s.payload, needs=s.needs))
    return TaskGraph(objective=objective, nodes=nodes, planner="keyword")


PLANNERS = [_try_openrouter, _try_openai, _try_gemini]


def plan_with_model(objective: str, *, force_keyword: bool = False) -> PlannerResult:
    """Model-driven planning with honest fallback. Always returns a graph."""
    if force_keyword:
        return PlannerResult(_keyword_graph(objective), "keyword", "forced")
    menu = discover_menu()
    errors: list[str] = []
    for fn in PLANNERS:
        try:
            graph, who = fn(objective, menu)
            graph.planner = who
            graph.replans = 0
            return PlannerResult(graph, who)
        except Exception as e:  # provider down/rate-limited/bad JSON: next, then fallback
            errors.append(f"{fn.__name__}: {type(e).__name__}: {e}")
            continue
    g = _keyword_graph(objective)
    g.planner = "keyword"
    return PlannerResult(g, "keyword", " | ".join(errors)[:400])


def replan(objective: str, graph: TaskGraph, failed: dict, results: dict) -> TaskGraph | None:
    """One adaptive round: ask the model for replacement nodes for failures.

    Returns a NEW graph = successful-so-far nodes (marked done via
    results) + replacement nodes for failed ones. None if the model
    chain fails (caller keeps the honest failure record).
    """
    menu = discover_menu()
    prompt = (
        f"Objective: {objective}\nPrevious graph failed nodes: {json.dumps(failed)[:1500]}\n"
        f"Completed node results: {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'extra'} for k, v in list(results.items())[:6]})[:2000]}\n"
        f"Capability menu kinds: {menu['workload_kinds']}\n"
        "Propose replacement nodes ONLY for the failed ones (new ids suffix -r1), "
        'same JSON schema {"nodes":[...]}. Keep payloads concrete.'
    )
    errors = []
    for fn in PLANNERS:
        try:
            repl_graph, who = fn(prompt + "\n(replan)", menu) if False else _replan_via(fn, prompt, menu, objective, graph)
            return repl_graph
        except Exception as e:
            errors.append(f"{fn.__name__}: {e}")
    return None


def _replan_via(fn, prompt, menu, objective, old_graph):
    # Reuse provider transports with the replan prompt as the objective.
    graph, who = fn(prompt, menu)
    graph.objective = objective
    graph.planner = who
    graph.replans = old_graph.replans + 1
    return graph, who
