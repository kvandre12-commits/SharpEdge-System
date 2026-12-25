"""Agent-layer path resolution (scripts/agents).

Agents historically used CWD-relative ``Path("outputs")`` — correct only
when launched from the repo root. This resolver honors SHARPEDGE_HOME,
else derives the repo root from this file (scripts/agents/paths.py ->
parents[2]), else falls back to CWD-relative "outputs" (legacy tests that
patch OUTDIR directly are unaffected: they patch the module attribute).
"""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    override = os.getenv("SHARPEDGE_HOME")
    if override:
        return Path(override).expanduser().resolve()
    derived = Path(__file__).resolve().parents[2]
    if (derived / "cockpit").is_dir() and (derived / "data").is_dir():
        return derived
    return Path.cwd()


def outputs_dir() -> Path:
    return repo_root() / "outputs"


def db_path(default: str = "data/spy_truth.db") -> Path:
    env = os.getenv("SPY_DB_PATH")
    if env:
        return Path(env).expanduser()
    # Default keeps legacy CWD-relative form when invoked from repo root;
    # relocated roots resolve through repo_root().
    derived = repo_root() / "data" / "spy_truth.db"
    return derived if derived.exists() or os.getenv("SHARPEDGE_HOME") else Path(default)
