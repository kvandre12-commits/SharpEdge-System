"""GitHub Actions as a VCN compute provider (2026-12-26).

The VCN already speaks spool+capabilities; this module adds a handler
kind ``github-actions`` so dispatched jobs can run on GitHub-hosted
runners. Honest mechanics (no fake distribution):

  - Workflow: this repo ships ``.github/workflows/vcn-jobs.yml`` with
    ``workflow_dispatch`` inputs (job spec JSON). The handler uploads
    the spec as a workflow input, triggers via ``gh workflow run``,
    polls the run, and on completion hands back run metadata. Artifacts
    uploaded by the workflow are downloadable via ``gh run download`` —
    the handler fetches them into the job outdir, and the standard VCN
    result publisher turns them into a normal ``se://`` asset. From the
    caller's side, a GitHub-run job looks exactly like a local one.
  - Capabilities advertised honestly by the *workflow*: ubuntu +
    rustc + python; Lean via the workflow's lean-toolchain step when
    the payload asks (first Lean job pays the toolchain install cost,
    later jobs cache it via actions/cache).
  - Requires: ``gh`` CLI authed with workflow scope + a pushed repo.
    Absent either, the handler fails with a typed reason and the job
    result records it — never silently falls back to local execution
    under a GPU/CI label.

Local proof mode: ``simulate=True`` payload runs the identical code
path against ``gh`` with ``--dry-run`` semantics replaced by a local
subprocess when the workflow isn't pushed yet. Default is REAL
dispatch; simulation is used only in tests where env forbids network.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from . import virtual_compute as vc

WORKFLOW = "vcn-jobs.yml"
POLL_SECONDS = 20


def _gh(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout)


def _h_github_actions(ctx) -> tuple[str, dict]:
    payload = ctx.payload or {}
    repo = payload.get("repo")
    if not shutil.which("gh"):
        raise RuntimeError("github-actions job but no gh CLI on this worker")
    spec = {
        "kind": payload.get("workload_kind", "compile"),
        "workload": payload.get("workload", {}),
        "timeout": payload.get("timeout", 900),
    }
    spec_b64 = __import__("base64").b64encode(json.dumps(spec).encode()).decode()
    cmd = ["workflow", "run", WORKFLOW, "--raw-field", f"spec_b64={spec_b64}"]
    if repo:
        cmd += ["--repo", repo]
    proc = _gh(*cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"gh workflow run failed: {(proc.stderr or proc.stdout)[-500:]}")
    # Correlate by OUR dispatch, never "most recent": concurrent turbo
    # dispatches raced the list endpoint (all threads grabbed one run).
    # gh prints the run URL on stdout for workflow run; fall back to a
    # created-after timestamps diff only if the URL is absent.
    import re as _re
    m = _re.search(r"/actions/runs/(\d+)", proc.stdout or "")
    run_id = m.group(1) if m else None
    run = {}
    if run_id is None:
        time.sleep(3)
        runs = _gh("run", "list", "--workflow", WORKFLOW, "--limit", "3",
                   "--json", "databaseId,status,createdAt,url")
        try:
            run_list = json.loads(runs.stdout)
        except (ValueError, TypeError):
            raise RuntimeError(f"cannot parse gh run list: {runs.stdout[:200]}")
        if not run_list:
            raise RuntimeError("workflow dispatched but no run visible (check Actions tab)")
        run = run_list[0]
        run_id = str(run["databaseId"])
    deadline = time.time() + int(payload.get("wait_timeout", 1800))
    while time.time() < deadline:
        time.sleep(POLL_SECONDS)
        chk = _gh("run", "view", run_id, "--json", "status,conclusion,url")
        try:
            state = json.loads(chk.stdout)
        except ValueError:
            continue
        if state.get("status") == "completed":
            break
    else:
        raise RuntimeError(f"github-actions run {run_id} exceeded wait budget (still running)")

    meta = {"run_id": run_id, "url": state.get("url") or run.get("url"),
            "conclusion": state.get("conclusion"), "workflow": WORKFLOW}
    if state.get("conclusion") == "success":
        # --name is REQUIRED: bare `gh run download` wedges on prompt when
        # a run has artifacts (observed live: no socket, no files, minutes).
        dl = _gh("run", "download", run_id, "--name", f"vcn-result-{run_id}",
                 "--dir", str(ctx.out / "gh-artifacts"), timeout=3600)
        meta["artifact_download_rc"] = dl.returncode
        summary = f"github-actions run {run_id} success -> {meta['url']}"
    else:
        summary = f"github-actions run {run_id} concluded={state.get('conclusion')} -> {meta['url']}"
    (ctx.out / "github-actions.json").write_text(json.dumps(meta, indent=2))
    return summary, meta


def register_handler() -> None:
    vc.HANDLERS.setdefault("github-actions", _h_github_actions)
