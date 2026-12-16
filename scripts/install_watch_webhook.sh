#!/usr/bin/env bash
# Install the WATCH-only Discord webhook via the on-device termux-dialog popup
# (same private-capture pattern used for the activation webhook on 2026-12-04).
# Dialog output goes to a temp file, a separate helper reads it (no stdin
# collision), the temp file is shredded, and the URL is never echoed.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v termux-dialog >/dev/null || { echo "termux-dialog unavailable"; exit 1; }

tmp="$(mktemp)"
trap 'shred -u "$tmp" 2>/dev/null || rm -f "$tmp"' EXIT

termux-dialog text -t "SharpEdge WATCH Discord webhook (paste URL)" > "$tmp"

if python3 scripts/_save_watch_webhook.py "$tmp"; then
  pkill -f "run_watch_observer.py" 2>/dev/null || true
  sleep 1
  mkdir -p runtime_logs
  nohup python -u scripts/run_watch_observer.py \
    --date "$(TZ=America/New_York date +%F)" --interval 60 --discord \
    > runtime_logs/watch_observer.log 2>&1 &
  echo "WATCH restarted with --discord, PID $!"
else
  echo "No webhook saved (canceled/invalid). WATCH stays on termux; nothing changed."
fi
