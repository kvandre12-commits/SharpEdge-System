#!/usr/bin/env python3
"""SharpEdge Unified Runtime — the single command interface.

  python3 scripts/se_runtime.py "render a mandel poster and verify the math"
  python3 scripts/se_runtime.py plan "<objective>"        # decompose only
  python3 scripts/se_runtime.py status                    # fabric snapshot (cockpit feed)
  python3 scripts/se_runtime.py resources                 # workers/assets/agents/tools

Describe an objective; SharpEdge decomposes it, discovers resources,
assigns workers, executes in parallel through the VCN spool, exchanges
assets via se:// handles, and delivers one summary artifact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cockpit.unified_runtime import decompose, discover_resources, run_objective, run_objective_graph, runtime_status  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpEdge Unified Runtime")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan"); p.add_argument("objective")
    p = sub.add_parser("run")
    p.add_argument("objective")
    p.add_argument("--no-publish", action="store_true")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--graph", action="store_true", help="model-planned DAG execution (adaptive)")
    p.add_argument("--keyword", action="store_true", help="force keyword planner (skip model chain)")
    sub.add_parser("status")
    sub.add_parser("resources")

    args = ap.parse_args()

    if args.cmd == "plan":
        print(json.dumps(decompose(args.objective).to_dict(), indent=2))
    elif args.cmd == "run":
        if args.graph:
            res = run_objective_graph(args.objective, force_keyword=args.keyword,
                                      publish=not args.no_publish, timeout=args.timeout)
            print(f"Objective: {args.objective}")
            print(f"Planner: {res['planner']}" + (f" ({res.get('planner_detail','')})" if res.get("planner_detail") else ""))
            for nid, r in res["node_results"].items():
                print(f"  [{r['status']}] {nid}: {(r.get('summary') or '')[:110]}")
                if r.get("output_handle"):
                    print(f"           -> {r['output_handle']}")
            print(f"Finished in {res['seconds']}s  ok={res['ok']} replanned={res['replanned']}")
            if res.get("summary_handle"):
                print(f"Summary artifact: {res['summary_handle']}")
            return 0 if res["ok"] else 1
        res = run_objective(args.objective, publish=not args.no_publish, timeout=args.timeout)
        print(f"Objective: {args.objective}")
        for r in res.results:
            print(f"  [{r['status']}] {r['kind']:<16} {r['summary']}")
            if r.get("output_handle"):
                print(f"           -> {r['output_handle']}")
        print(f"Finished in {res.seconds:.1f}s")
        if res.summary_handle:
            print(f"Summary artifact: {res.summary_handle}")
        return 0 if all(r["status"] == "done" for r in res.results) else 1
    elif args.cmd == "status":
        status = runtime_status()
        # Also drop the machine-readable feed the cockpit lane consumes.
        from cockpit.sharpedge_paths import outputs_dir
        out = outputs_dir() / "unified_runtime_status.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(status, indent=2))
        print(json.dumps(status, indent=2))
        print(f"# feed written: {out}")
    elif args.cmd == "resources":
        print(json.dumps(discover_resources(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
