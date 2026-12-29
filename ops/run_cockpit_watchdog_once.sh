#!/data/data/com.termux/files/usr/bin/bash
# Idempotently keep the local SharpEdge station alive across process loss/reboots.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT_DIR="$ROOT_DIR/outputs"
PORT="${COCKPIT_PORT:-8777}"
LAUNCHER="${SHARPEDGE_WATCHDOG_LAUNCHER:-$ROOT_DIR/cockpit/run_local_dashboard.sh}"
LOG_FILE="${SHARPEDGE_WATCHDOG_LOG:-$OUTPUT_DIR/cockpit_watchdog.log}"
DASHBOARD_LOG="${SHARPEDGE_WATCHDOG_DASHBOARD_LOG:-$OUTPUT_DIR/cockpit_watchdog_dashboard.log}"
PID_FILE="${SHARPEDGE_WATCHDOG_PID_FILE:-$OUTPUT_DIR/cockpit_watchdog_dashboard.pid}"
LOCK_DIR="${SHARPEDGE_WATCHDOG_LOCK_DIR:-$OUTPUT_DIR/.cockpit_watchdog.lock}"
STARTUP_WAIT_SECONDS="${SHARPEDGE_WATCHDOG_STARTUP_WAIT_SECONDS:-12}"
# SIGKILL fix (2026-12-13): the dashboard default 5s rebuild loop ate ~2.5GB
# per make_cockpit.py run and Android LMK killed the whole Termux session.
# Watchdog relaunches now use a sane interval, market hours only, capped log.
INTERVAL="${SHARPEDGE_WATCHDOG_INTERVAL:-60}"
DASHBOARD_LOG_MAX_BYTES="${SHARPEDGE_WATCHDOG_DASHBOARD_LOG_MAX_BYTES:-52428800}"

mkdir -p "$OUTPUT_DIR"
touch "$LOG_FILE" "$DASHBOARD_LOG"

log_line() {
  printf '%s %s\n' "$(date -Is)" "$*" >> "$LOG_FILE"
}

port_is_live() {
  python3 - "$PORT" <<'PY'
import socket
import sys

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(0.5)
    raise SystemExit(0 if sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}

loop_is_alive() {
  # Liveness of the rebuild loop itself, not just the static server.
  # 2026-12-14: the loop died at 13:14 ET while the orphaned http.server
  # kept answering on $PORT, so port-only "healthy" checks silently
  # stranded a frozen signal.json for 40 minutes.
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [ -n "$pid" ] && [ -d "/proc/$pid" ] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q run_local_dashboard
}

if port_is_live && loop_is_alive; then
  log_line "healthy port=$PORT action=none"
  exit 0
fi

if port_is_live; then
  log_line "loop_dead port=$PORT action=relaunch_loop_only"
fi

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  log_line "restart_skipped reason=watchdog_lock_held port=$PORT"
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

# Re-check after acquiring the lock; another watchdog may have won the race.
# Must require the loop too, or a dead-loop/live-port station bails here.
if port_is_live && loop_is_alive; then
  log_line "healthy_after_lock port=$PORT action=none"
  exit 0
fi

if [ ! -x "$LAUNCHER" ]; then
  log_line "restart_failed reason=launcher_missing launcher=$LAUNCHER"
  exit 1
fi

# Market-hours guard (NY): outside Mon-Fri 08:30-16:30 do not (re)launch the
# heavy rebuild loop. The static server orphan keeps serving last build.
NY_HHMM="$(TZ=America/New_York date +%H%M)"
NY_DOW="$(TZ=America/New_York date +%u)"
if [ "$NY_DOW" -gt 5 ] || [ "$NY_HHMM" -lt 0830 ] || [ "$NY_HHMM" -ge 1630 ]; then
  log_line "restart_deferred reason=outside_market_hours ny_hhmm=$NY_HHMM dow=$NY_DOW port=$PORT"
  exit 0
fi

# Cap the dashboard log so a chatty loop can never eat the disk again.
LOG_SIZE="$(stat -c%s "$DASHBOARD_LOG" 2>/dev/null || echo 0)"
if [ "$LOG_SIZE" -gt "$DASHBOARD_LOG_MAX_BYTES" ]; then
  tail -c 1000000 "$DASHBOARD_LOG" > "$DASHBOARD_LOG.cap" 2>/dev/null && cat "$DASHBOARD_LOG.cap" > "$DASHBOARD_LOG" && rm -f "$DASHBOARD_LOG.cap"
  log_line "dashboard_log_capped from_bytes=$LOG_SIZE max_bytes=$DASHBOARD_LOG_MAX_BYTES"
fi

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock >/dev/null 2>&1 || true
fi

nohup env \
  COCKPIT_PORT="$PORT" \
  COCKPIT_INTERVAL="$INTERVAL" \
  COCKPIT_OPEN_BROWSER= \
  COCKPIT_OPEN_OPERATOR_SURFACE= \
  bash "$LAUNCHER" >> "$DASHBOARD_LOG" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"
log_line "restart_started pid=$pid port=$PORT launcher=$LAUNCHER"

sleep "$STARTUP_WAIT_SECONDS"
if port_is_live && loop_is_alive; then
  log_line "restart_verified pid=$pid port=$PORT"
  exit 0
fi

log_line "restart_failed pid=$pid port=$PORT reason=port_not_live_after_wait"
exit 1
