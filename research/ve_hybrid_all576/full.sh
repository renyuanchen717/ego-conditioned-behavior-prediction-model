#!/bin/bash
cd "$(dirname "$0")" || exit 1
source env.sh
set -eu
exec 8>"$VE_WORK/full.lock"
flock -n 8
python tests/verify.py
python tests/check_panel.py
python protocol.py
python monitor.py >"$VE_WORK/monitor.log" 2>&1 &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
for workers in "${WORKERS:-4}" 2 1; do
    if WORKERS="$workers" python launch.py; then
        python protocol.py
        python summarize.py
        exit 0
    fi
    echo "Retry failed or interrupted cases with less concurrency"
done
exit 1
