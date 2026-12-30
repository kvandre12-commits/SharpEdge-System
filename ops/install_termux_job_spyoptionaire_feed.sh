#!/data/data/com.termux/files/usr/bin/bash
# Install the reboot-persistent Android JobScheduler poll for the SpyOptionaire
# TA commentary feed. JobScheduler is periodic (not time-of-day cron), so we
# poll lightly and lean on the ingester's idempotent upsert: each of the
# ~3 daily posts (pre-market ~9AM, daily ~5:30PM, weekly Fri ~6PM ET) is picked
# up within one period of landing, and empty polls are a no-op.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUNNER="$ROOT_DIR/ops/run_spyoptionaire_feed_once.sh"
JOB_ID="${SPYOPTIONAIRE_FEED_JOB_ID:-8790}"
PERIOD_MS="${SPYOPTIONAIRE_FEED_PERIOD_MS:-3600000}"   # hourly
NETWORK="${SPYOPTIONAIRE_FEED_NETWORK:-any}"

if ! command -v termux-job-scheduler >/dev/null 2>&1; then
  echo "termux-job-scheduler is unavailable; install/enable Termux:API." >&2
  exit 1
fi
if [ ! -x "$RUNNER" ]; then
  echo "runner is missing or not executable: $RUNNER" >&2
  exit 1
fi

termux-job-scheduler \
  --script "$RUNNER" \
  --job-id "$JOB_ID" \
  --period-ms "$PERIOD_MS" \
  --network "$NETWORK" \
  --battery-not-low false \
  --storage-not-low false \
  --charging false \
  --persisted true

echo "installed persisted SpyOptionaire feed job id=$JOB_ID period_ms=$PERIOD_MS network=$NETWORK"
echo "runner=$RUNNER"
termux-job-scheduler --pending
