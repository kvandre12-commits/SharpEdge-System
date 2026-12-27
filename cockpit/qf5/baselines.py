"""QF5 frozen-baseline preservation (mission req. 1).

Hashes every file under a baseline directory into an append-only
manifest, and verifies the tree still matches. The Dec 11 pristine
package and the Dec 27 price-refresh working copy are frozen here;
nothing downstream may write into them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def hash_tree(root: str | Path, *, exclude_names: frozenset[str] = frozenset()
              ) -> dict[str, dict]:
    """{relative_path: {sha256, size}} for every file under root."""
    root = Path(root)
    out: dict[str, dict] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in exclude_names:
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out[str(p.relative_to(root))] = {"sha256": h.hexdigest(),
                                         "size": p.stat().st_size}
    return out


def freeze(root: str | Path, manifest_path: str | Path, *,
           label: str) -> dict:
    """Write a sha256 manifest (sha256sum-compatible lines + JSON sidecar)."""
    tree = hash_tree(root)
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{v['sha256']}  {k}" for k, v in sorted(tree.items())]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sidecar = {"label": label, "root": str(root), "files": tree,
               "file_count": len(tree),
               "total_bytes": sum(v["size"] for v in tree.values())}
    manifest_path.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    return sidecar


def verify(root: str | Path, manifest_path: str | Path) -> dict:
    """Re-hash and diff against the frozen manifest. Any drift = REJECT."""
    root = Path(root)
    recorded: dict[str, str] = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, _, rel = line.partition("  ")
        if not rel:
            sha, _, rel = line.partition(" ")
        recorded[rel.strip()] = sha.strip()
    current = hash_tree(root)
    problems: list[str] = []
    for rel, sha in sorted(recorded.items()):
        if rel not in current:
            problems.append(f"MISSING {rel}")
        elif current[rel]["sha256"] != sha:
            problems.append(f"CHANGED {rel}")
    for rel in sorted(current):
        if rel not in recorded:
            problems.append(f"ADDED   {rel}")
    return {"ok": not problems, "problems": problems,
            "files_recorded": len(recorded),
            "files_current": len(current)}
