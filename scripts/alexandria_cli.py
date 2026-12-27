#!/usr/bin/env python3
"""ALEXANDRIA CLI — the Universal Creative Library surface.

  python3 scripts/alexandria_cli.py stats
  python3 scripts/alexandria_cli.py search <query> [--cls C] [--category CAT] [--license L]
  python3 scripts/alexandria_cli.py show <id>
  python3 scripts/alexandria_cli.py sheet <query> [--cls C] [--name N]   # contact sheet PNG
  python3 scripts/alexandria_cli.py seed                                # founding sweep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cockpit.alexandria import get, search, stats  # noqa: E402
from cockpit.alexandria_contact import contact_sheet  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="ALEXANDRIA creative library")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    p = sub.add_parser("search")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--cls"); p.add_argument("--category"); p.add_argument("--license")
    p = sub.add_parser("show"); p.add_argument("id")
    p = sub.add_parser("sheet")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--cls"); p.add_argument("--name", default="contact-sheet")
    sub.add_parser("seed")
    sub.add_parser("federation")
    p = sub.add_parser("register-remote")
    p.add_argument("id"); p.add_argument("--url", required=True); p.add_argument("--sha256", required=True)
    p.add_argument("--size", type=int, default=0)
    p = sub.add_parser("materialize"); p.add_argument("id")
    p = sub.add_parser("commission"); p.add_argument("capability"); p.add_argument("entry_id")
    p = sub.add_parser("complete"); p.add_argument("capability"); p.add_argument("--evidence", required=True)

    args = ap.parse_args()
    if args.cmd == "stats":
        print(json.dumps(stats(), indent=2))
    elif args.cmd == "search":
        for e in search(args.query, category=getattr(args, "category", None),
                        cls=args.cls, license=getattr(args, "license", None)):
            print(f"[{e['cls']:<9}] {e['id']:<28} {e['category']:<14} {e['title']}")
    elif args.cmd == "show":
        e = get(args.id)
        print(json.dumps(e, indent=2) if e else f"no entry: {args.id}")
        return 0 if e else 1
    elif args.cmd == "sheet":
        print(contact_sheet(args.query, cls=args.cls, out_name=args.name))
    elif args.cmd == "seed":
        import scripts.alexandria_seed as seed  # noqa
    elif args.cmd == "federation":
        from cockpit.alexandria_federation import federation_stats
        print(json.dumps(federation_stats(), indent=2))
    elif args.cmd == "register-remote":
        from cockpit.alexandria_federation import register_remote
        print(json.dumps(register_remote(args.id, url=args.url, sha256=args.sha256, size=args.size), indent=2)[:400])
    elif args.cmd == "materialize":
        from cockpit.alexandria_federation import materialize
        print(materialize(args.id))
    elif args.cmd == "commission":
        from cockpit.alexandria_commissions import commission
        print(json.dumps(commission(args.capability, args.entry_id), indent=2))
    elif args.cmd == "complete":
        from cockpit.alexandria_commissions import complete
        print(json.dumps(complete(args.capability, evidence=args.evidence), indent=2))
    return 0


if __name__ == "__main__":
    # seed needs package context; run as module when invoked that way
    sys.exit(main())
