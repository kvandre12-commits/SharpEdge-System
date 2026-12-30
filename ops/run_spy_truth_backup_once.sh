#!/data/data/com.termux/files/usr/bin/bash
# Bounded entrypoint for the spy_truth verified-backup discipline.
# Daily-window budgeted: runs the backup only when the newest snapshot is
# older than the window; otherwise exits 0 silently (idempotent).
set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$ROOT_DIR/ops/backup_spy_truth.sh" --if-stale
