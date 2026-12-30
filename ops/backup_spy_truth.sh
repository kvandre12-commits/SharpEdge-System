#!/data/data/com.termux/files/usr/bin/bash
# backup_spy_truth.sh -- verified, self-pruning snapshot of spy_truth.db.
#
# Mission-2 generalization of ~/.code_puppy/kennel/kennel-backup.sh: same
# discipline, second database. Online (WAL-safe) snapshot, integrity +
# row-parity verification before trust, keep-N prune, every rejection and
# prune logged. A backup you never verified is a rumor.
#
# Usage:  bash backup_spy_truth.sh            # take + verify + prune
#         KEEP=20 bash backup_spy_truth.sh
#         bash backup_spy_truth.sh --if-stale # only if >MAX_AGE_H since last good
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DB="${SPY_TRUTH_DB:-$ROOT_DIR/data/spy_truth.db}"
BACKUP_DIR="${SPY_TRUTH_BACKUP_DIR:-$ROOT_DIR/data/backups}"
LOG="$BACKUP_DIR/backup.log"
KEEP="${KEEP:-10}"
MAX_AGE_H="${MAX_AGE_H:-24}"
PREFIX="spy_truth.autobackup."
VERIFY_TABLES="bars_daily options_chain_snapshots overlays_daily"

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

[ -f "$DB" ] || { echo "FATAL: no spy_truth at $DB" >&2; exit 1; }
mkdir -p "$BACKUP_DIR"

# Throttle: bail quietly if a recent snapshot already exists.
if [ "${1:-}" = "--if-stale" ]; then
  NEWEST="$(ls -1t "$BACKUP_DIR/${PREFIX}"*.db 2>/dev/null | head -1 || true)"
  if [ -n "$NEWEST" ]; then
    AGE_S=$(( $(date +%s) - $(stat -c %Y "$NEWEST") ))
    if [ "$AGE_S" -lt $(( MAX_AGE_H * 3600 )) ]; then
      exit 0
    fi
  fi
fi

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$BACKUP_DIR/${PREFIX}${TS}.db"

# 1. Online snapshot -- safe while the cockpit writes (WAL mode).
sqlite3 "$DB" ".backup '$OUT'"

# 2. Trust nothing: integrity AND row parity on the key tables.
COPY_OK="$(sqlite3 "$OUT" 'PRAGMA integrity_check;' 2>&1 | head -1)"
PARITY_OK=1
for T in $VERIFY_TABLES; do
  LIVE_N="$(sqlite3 "$DB" "SELECT count(*) FROM $T;" 2>/dev/null || echo MISSING)"
  COPY_N="$(sqlite3 "$OUT" "SELECT count(*) FROM $T;" 2>/dev/null || echo MISSING)"
  # Missing on EITHER side is a parity failure -- two MISSINGs agreeing is
  # not verification (proven 2026-12-30 with a bogus-schema DB).
  if [ "$LIVE_N" = "MISSING" ] || [ "$COPY_N" = "MISSING" ] || [ "$LIVE_N" != "$COPY_N" ]; then
    PARITY_OK=0
    log "PARITY MISMATCH $T live=$LIVE_N copy=$COPY_N"
  fi
done

if [ "$COPY_OK" != "ok" ] || [ "$PARITY_OK" != "1" ]; then
  rm -f "$OUT"
  log "REJECTED snapshot (integrity='$COPY_OK' parity_ok=$PARITY_OK) -- deleted bad copy"
  exit 2
fi
log "OK snapshot $OUT ($(du -h "$OUT" | cut -f1))"

# 3. Prune: keep the KEEP newest autobackups, drop older ones.
mapfile -t OLD < <(ls -1t "$BACKUP_DIR/${PREFIX}"*.db 2>/dev/null | tail -n +$((KEEP + 1)))
for f in "${OLD[@]:-}"; do
  [ -n "$f" ] && rm -f "$f" && log "pruned $f"
done

log "done (retaining up to $KEEP snapshots)"
