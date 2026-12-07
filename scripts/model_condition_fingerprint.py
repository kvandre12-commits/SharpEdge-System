#!/usr/bin/env python3
"""Deterministically fingerprint SharpEdge's decision-sensitive Python AST.

This is a semantic drift guard, not a whole-file checksum. It fingerprints
conditions and named risk/score/weight assignments while ignoring comments,
formatting, imports, provider wiring, and line movement.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "scripts" / "agents"
SENSITIVE = (
    "aggression", "allow", "block", "cap", "confidence", "gate", "limit",
    "permission", "risk", "score", "stop", "threshold", "trim", "veto", "weight",
)


def tracked_agent_paths() -> list[str]:
    output = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "scripts/agents"],
        cwd=ROOT, text=True,
    )
    return sorted(path for path in output.splitlines() if path.endswith(".py"))


def head_source(path: str) -> str:
    return subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT, text=True)


def target_names(node: ast.AST) -> Iterable[str]:
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from target_names(item)
    elif isinstance(node, ast.Attribute):
        yield node.attr
    elif isinstance(node, ast.Subscript):
        # Capture string-key assignments such as result["risk_cap"] = ...
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            yield node.slice.value


def sensitive_assignment(node: ast.AST) -> bool:
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    return any(
        token in name.lower()
        for target in targets
        for name in target_names(target)
        for token in SENSITIVE
    )


def semantic_records(source: str, path: str) -> list[dict[str, str]]:
    tree = ast.parse(source, filename=path)
    records: list[dict[str, str]] = []
    for node in ast.walk(tree):
        kind = None
        payload: ast.AST | None = None
        if isinstance(node, (ast.If, ast.While, ast.Assert)):
            kind, payload = type(node).__name__, node.test
        elif isinstance(node, ast.IfExp):
            kind, payload = "IfExp", node.test
        elif isinstance(node, ast.Compare):
            kind, payload = "Compare", node
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and sensitive_assignment(node):
            kind, payload = "SensitiveAssignment", node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.args.defaults or any(default is not None for default in node.args.kw_defaults)
        ):
            # Defaults often hide threshold values; include only signature/defaults.
            signature = ast.arguments(
                posonlyargs=node.args.posonlyargs, args=node.args.args,
                vararg=node.args.vararg, kwonlyargs=node.args.kwonlyargs,
                kw_defaults=node.args.kw_defaults, kwarg=node.args.kwarg,
                defaults=node.args.defaults,
            )
            kind, payload = "FunctionDefaults", signature
        if kind and payload is not None:
            records.append({"kind": kind, "ast": ast.dump(payload, include_attributes=False)})
    return sorted(records, key=lambda item: (item["kind"], item["ast"]))


def fingerprint(records: object) -> str:
    raw = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def snapshot(source_kind: str = "worktree") -> dict:
    files = {}
    for relative in tracked_agent_paths():
        source = head_source(relative) if source_kind == "head" else (ROOT / relative).read_text()
        records = semantic_records(source, relative)
        files[relative] = {"fingerprint": fingerprint(records), "record_count": len(records)}
    return {
        "schema": "sharpedge.model_condition_fingerprint.v1",
        "source": source_kind,
        "files": files,
        "fingerprint": fingerprint(files),
    }


def compare() -> dict:
    baseline, current = snapshot("head"), snapshot("worktree")
    changed = sorted(
        path for path in set(baseline["files"]) | set(current["files"])
        if baseline["files"].get(path) != current["files"].get(path)
    )
    return {
        "schema": "sharpedge.model_condition_comparison.v1",
        "baseline_fingerprint": baseline["fingerprint"],
        "current_fingerprint": current["fingerprint"],
        "conditions_unchanged": not changed,
        "changed_files": changed,
        "file_count": len(current["files"]),
        "semantic_record_count": sum(v["record_count"] for v in current["files"].values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="write comparison JSON")
    args = parser.parse_args()
    result = compare()
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(text + "\n")
    return 0 if result["conditions_unchanged"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
