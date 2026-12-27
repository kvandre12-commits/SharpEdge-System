"""Portable path resolution for SharpEdge (recovery slice, 2026-12-25).

One rule, everywhere: SHARPEDGE_HOME env override wins; otherwise derive
from this file's location (repo root = parent of cockpit/); the legacy
``~/SharpEdge-System`` layout is the fallback only when the derived root
does not look like a SharpEdge checkout. Bridge counterpart lives in the
Bridge repo (same env names) so the two repos stay independently movable.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_HOME = "SHARPEDGE_HOME"
ENV_BRIDGE_SRC = "SHARPEDGE_BRIDGE_SRC"


def repo_root() -> Path:
    override = os.getenv(ENV_HOME)
    if override:
        return Path(override).expanduser().resolve()
    here = Path(__file__).resolve()
    # cockpit/sharpedge_paths.py -> repo root is one level up.
    derived = here.parent.parent
    if (derived / "cockpit").is_dir() and (derived / "data").is_dir():
        return derived
    legacy = Path.home() / "SharpEdge-System"
    return legacy if legacy.exists() else derived


def outputs_dir() -> Path:
    return repo_root() / "outputs"


def data_dir() -> Path:
    return repo_root() / "data"


def db_path() -> Path:
    return Path(os.getenv("SPY_DB_PATH") or (data_dir() / "spy_truth.db")).expanduser()


def bridge_src() -> Path:
    override = os.getenv(ENV_BRIDGE_SRC)
    if override:
        return Path(override).expanduser()
    derived = repo_root().parent / "SharpEdge-Robinhood-Bridge" / "src"
    if derived.exists():
        return derived
    return Path.home() / "SharpEdge-Robinhood-Bridge" / "src"
