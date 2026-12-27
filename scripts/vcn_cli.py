#!/usr/bin/env python3
"""SharpEdge Virtual Compute Network CLI (dispatcher surface).

  python3 scripts/vcn_cli.py workers [--all]
  python3 scripts/vcn_cli.py discover <capability> [--gpu] [--min-ram MB]
  python3 scripts/vcn_cli.py submit <kind> [--title T] [--needs-gpu] [--payload-json FILE|-]
  python3 scripts/vcn_cli.py jobs [--status S]
  python3 scripts/vcn_cli.py job <job_id>
  python3 scripts/vcn_cli.py demo [--seconds N]

`demo` runs the full fabric locally: registers this machine, submits a
math-verify + render + research batch, and processes them through a
LocalWorker — results return as se:// handles you can stream/fetch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cockpit.virtual_compute import (  # noqa: E402
    LocalWorker,
    discover,
    get_job,
    list_jobs,
    list_workers,
    submit_job,
)


def _main() -> int:
    ap = argparse.ArgumentParser(description="SharpEdge VCN dispatcher")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("workers"); p.add_argument("--all", action="store_true")
    p = sub.add_parser("discover")
    p.add_argument("capability", nargs="?", default=None)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--min-ram", type=float, default=0.0, help="MiB")
    p = sub.add_parser("submit")
    p.add_argument("kind")
    p.add_argument("--title", default="")
    p.add_argument("--needs-gpu", action="store_true")
    p.add_argument("--payload-json", default=None, help="file path or - for stdin")
    p = sub.add_parser("jobs"); p.add_argument("--status")
    p = sub.add_parser("job"); p.add_argument("job_id")
    p = sub.add_parser("demo"); p.add_argument("--seconds", type=float, default=90.0)

    args = ap.parse_args()

    if args.cmd == "workers":
        for w in list_workers(include_stale=args.all):
            gpu = ",".join(g["name"][:40] for g in w.get("gpu", [])) or "(none)"
            print(f"{w['worker_id']:<38} os={w.get('os')}/{w.get('arch')} cpu={w.get('cpu_count')} "
                  f"ram_free={int(w.get('ram_free_bytes',0))/1e9:.1f}G gpu=[{gpu}] "
                  f"caps={','.join(w.get('capabilities', []))} running={w.get('running_jobs',0)} "
                  f"fresh={w.get('fresh')}")
    elif args.cmd == "discover":
        hits = discover(args.capability, gpu=args.gpu, min_ram_bytes=int(args.min_ram * 1024 * 1024))
        print(json.dumps([{"worker_id": w["worker_id"], "capabilities": w["capabilities"],
                           "cpu_count": w["cpu_count"], "gpu_available": any(g.get("available") for g in w.get("gpu", []))} for w in hits], indent=2))
    elif args.cmd == "submit":
        if args.payload_json == "-":
            payload = json.loads(sys.stdin.read())
        elif args.payload_json:
            payload = json.loads(Path(args.payload_json).read_text())
        else:
            payload = {}
        jid = submit_job(args.kind, payload=payload, title=args.title,
                         needs={"gpu": args.needs_gpu} if args.needs_gpu else {})
        print(jid)
    elif args.cmd == "jobs":
        for j in list_jobs(args.status):
            print(f"{j['job_id']:<28} {j['status']:<8} {j['kind']:<12} {j.get('title','')}")
    elif args.cmd == "job":
        print(json.dumps(get_job(args.job_id), indent=2))
    elif args.cmd == "demo":
        worker = LocalWorker()
        worker.register()
        print(f"registered {worker.worker_id} caps={worker.desc['capabilities']}")
        ids = [
            submit_job("math-verify", {
                "checks": [
                    {"type": "eval", "expr": "sin(pi/2)", "expected": 1.0},
                    {"type": "eval", "expr": "sqrt(144)", "expected": 12.0},
                ]}, title="demo math"),
            submit_job("render", {"scene": "mandel", "width": 96, "height": 64, "seed": 7},
                       title="demo render"),
            submit_job("research", {"tasks": [
                {"id": "t-add", "code": "print(20+22)"},
                {"id": "t-fib", "code": "a,b=0,1\nfor _ in range(10): a,b=b,a+b\nprint(a)"},
            ]}, title="demo research"),
        ]
        print("submitted:", ids)
        done = worker.run_loop(max_seconds=args.seconds)
        print(f"processed {done} job(s)")
        for jid in ids:
            j = get_job(jid)
            r = j.get("result") or {}
            print(f"  {jid}: {j['status']} — {r.get('summary','(no summary)')}")
            if r.get("output_handle"):
                print(f"    output: {r['output_handle']}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
