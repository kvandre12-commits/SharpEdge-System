#!/usr/bin/env python3
"""SharpEdge unified storage CLI (agent + operator surface).

  python3 scripts/storage_cli.py list [--backend B] [--tier T]
  python3 scripts/storage_cli.py resolve <handle>
  python3 scripts/storage_cli.py retrieve <handle> [--dest DIR]
  python3 scripts/storage_cli.py roots
  python3 scripts/storage_cli.py writers
  python3 scripts/storage_cli.py archive <path> <name> [--tier R|C] [--force]

Handles are logical: se://<backend>/<name>@<hash16>. Read paths never
mutate the hot tree. `archive` is destructive (verified evict) and
refuses while cockpit writers are alive unless --force.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cockpit.storage_interface import (  # noqa: E402
    StorageError,
    active_writers,
    archive_and_evict,
    configured_roots,
    list_assets,
    repo_root,
    resolve,
    retrieve,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpEdge unified storage")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list")
    p.add_argument("--backend")
    p.add_argument("--tier")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("resolve")
    p.add_argument("handle")

    p = sub.add_parser("retrieve")
    p.add_argument("handle")
    p.add_argument("--dest")

    sub.add_parser("roots")
    sub.add_parser("writers")

    p = sub.add_parser("archive")
    p.add_argument("path")
    p.add_argument("name")
    p.add_argument("--tier", default="C", choices=["R", "C", "E"])
    p.add_argument("--force", action="store_true", help="override writer guard (quiesced trees only)")

    args = ap.parse_args()
    try:
        if args.cmd == "list":
            assets = list_assets(args.backend, args.tier)
            if args.json:
                print(json.dumps([a.to_dict() for a in assets], indent=2))
            else:
                for a in assets:
                    print(f"{a.handle:<62} tier={a.tier} files={a.files:>5} "
                          f"arc={a.archive_bytes/1e6:8.1f}MB src={a.source_bytes/1e6:8.1f}MB")
                print(f"# {len(assets)} assets")
        elif args.cmd == "resolve":
            print(json.dumps(resolve(args.handle).to_dict(), indent=2))
        elif args.cmd == "retrieve":
            dest = Path(args.dest) if args.dest else None
            print(retrieve(args.handle, dest))
        elif args.cmd == "roots":
            for r in configured_roots():
                print(f"{r.kind:<10} {r.path} ({'present' if r.path.is_dir() else 'ABSENT'})")
            print(f"# repo_root: {repo_root()}")
        elif args.cmd == "writers":
            w = active_writers()
            if w:
                print("\n".join(w))
            else:
                print("(none — destructive archive permitted)")
        elif args.cmd == "archive":
            print(json.dumps(archive_and_evict(Path(args.path), args.name, args.tier, args.force), indent=2))
    except StorageError as e:
        print(f"STORAGE ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
