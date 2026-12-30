#!/data/data/com.termux/files/usr/bin/bash
# Idempotently pull the latest SpyOptionaire (DaddyAI) TA commentary into
# data/spyoptionaire.db. Safe to run on a timer: one cheap HTTP GET, and the
# ingester upserts, so re-runs with no new posts are a quiet no-op.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT_DIR="$ROOT_DIR/outputs"
SCRIPT="$ROOT_DIR/scripts/spyoptionaire_feed.py"
LOG_FILE="${SPYOPTIONAIRE_FEED_LOG:-$OUTPUT_DIR/spyoptionaire_feed.log}"
LOCK_DIR="${SPYOPTIONAIRE_FEED_LOCK_DIR:-$OUTPUT_DIR/.spyoptionaire_feed.lock}"

mkdir -p "$OUTPUT_DIR"
touch "$LOG_FILE"

log_line() {
  printf '%s %s\n' "$(date -Is)" "$*" >> "$LOG_FILE"
}

if [ ! -f "$SCRIPT" ]; then
  log_line "skip reason=ingester_missing path=$SCRIPT"
  echo "spyoptionaire ingester missing: $SCRIPT" >&2
  exit 1
fi

# Single-flight: never let two timer fires stomp the same DB.
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  log_line "skip reason=lock_held"
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

cd "$ROOT_DIR"
if out="$(python3 "$SCRIPT" 2>&1)"; then
  log_line "ok $out"
else
  rc=$?
  log_line "error rc=$rc $out"
  exit "$rc"
fi
