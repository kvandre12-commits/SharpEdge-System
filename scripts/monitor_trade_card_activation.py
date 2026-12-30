#!/usr/bin/env python3
"""Cards monitor shim -- canonical brain lives in SharpEdge-System.

Mission 5 (2026-12-30): the System/Cards monitor twins diverged (System:
invalidation tap + outcome-first targets; Cards: auto-level derivation).
System's monitor is now canonical with both. This file keeps Cards'
import surface (packet builder, dispatcher, tests) working by loading
System's monitor and re-exporting its names. Cards keeps its identity:
packet building + feed scripts. The evaluator has one home.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HOME = Path.home()
for _p in (_HOME / "SharpEdge-System" / "scripts", _HOME / "SharpEdge-System" / "cockpit"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Load System's canonical monitor under its own module name without
# executing the Cards file again (avoid self-import recursion).
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "_system_monitor_canonical",
    _HOME / "SharpEdge-System" / "scripts" / "monitor_trade_card_activation.py",
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)

# Re-export everything the canonical module defines (no hand-list: the
# surface is whatever System's monitor actually has today).
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})


def deliver(card, args):  # noqa: ANN001 - shim passthrough
    """Delegate to the canonical deliver, honoring shim-level patches.

    Tests (and Cards callers) patch ``monitor.send_discord`` on THIS module;
    the canonical deliver closes over its own module global. Rebind the
    canonical names to the shim's current bindings for the call so patches
    on either name take effect exactly once.
    """
    _mod.send_discord = send_discord  # noqa: F821 - bound by globals().update above
    _mod.termux_notify = termux_notify  # noqa: F821
    return _mod.deliver(card, args)

__all__ = [n for n in dir(_mod) if not n.startswith("__")]
