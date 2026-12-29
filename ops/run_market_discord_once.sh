#!/data/data/com.termux/files/usr/bin/bash
# Bounded JobScheduler entrypoint. Supervisors own their ET/session gates.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Independent receipt/advisory processes start first and return immediately.
# Failure is logged by the dispatcher but cannot gate the canonical card.
python3 "$ROOT/scripts/trade_card_sidecar_dispatcher.py" || true

# Canonical trade-card dispatcher remains authoritative and unchanged.
exec python3 "$ROOT/scripts/market_discord_dispatcher.py"
