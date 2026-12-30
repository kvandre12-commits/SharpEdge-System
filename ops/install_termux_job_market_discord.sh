#!/data/data/com.termux/files/usr/bin/bash
# Install the reboot-persistent, market-session-gated Discord alert poll.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUNNER="$ROOT/ops/run_market_discord_once.sh"
JOB_ID="${MARKET_DISCORD_JOB_ID:-8791}"
PERIOD_MS="${MARKET_DISCORD_PERIOD_MS:-900000}"  # Android minimum: 15 min

command -v termux-job-scheduler >/dev/null || {
  echo "termux-job-scheduler unavailable; Termux:API is required" >&2; exit 1;
}
chmod 700 "$RUNNER"
termux-job-scheduler \
  --script "$RUNNER" --job-id "$JOB_ID" --period-ms "$PERIOD_MS" \
  --network any --battery-not-low false --storage-not-low false \
  --charging false --persisted true
printf 'installed market Discord job id=%s period_ms=%s\n' "$JOB_ID" "$PERIOD_MS"
termux-job-scheduler --pending
