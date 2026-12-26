#!/usr/bin/env python3
"""Portable VCN worker — runs anywhere Python 3.11+ runs (Termux, Linux,
Windows, servers). Needs only this repo's cockpit package + a spool root
(shared FS / LAN / cloud mount). No third-party deps for the worker loop.

  python3 scripts/vcn_worker.py probe [--id ID]
  python3 scripts/vcn_worker.py loop [--seconds N] [--interval S] [--id ID] [--no-publish]

For remote deployment: copy SharpEdge-System (cockpit/ + scripts/) to the
machine, point SHARPEDGE_COMPUTE_ROOT at the shared spool (Syncthing,
SMB/NFS, rclone mount, adb pull/push mirror), SHARPEDGE_STORAGE_LOCAL at
the same backend layout, and run `loop`. The worker registers itself,
heartbeats, claims matching jobs, and publishes results as se:// assets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cockpit.virtual_compute import LocalWorker, probe_capabilities  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpEdge VCN portable worker")
    ap.add_argument("cmd", choices=["probe", "loop"])
    ap.add_argument("--id", default=None)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--no-publish", action="store_true")
    args = ap.parse_args()

    if args.cmd == "probe":
        print(json.dumps(probe_capabilities(args.id), indent=2))
        return 0

    worker = LocalWorker(args.id, publish=not args.no_publish)
    worker.register()
    print(f"VCN worker {worker.worker_id} registered "
          f"caps={worker.desc.get('capabilities')} cpu={worker.desc.get('cpu_count')}", flush=True)
    done = worker.run_loop(max_seconds=args.seconds, interval=args.interval)
    print(f"VCN worker {worker.worker_id} done: {done} job(s) processed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
