#!/bin/bash
# Observe the current scheduler. Retry failed scenes once at lower concurrency.
set -e
cd "$(dirname "$0")"
python a6_paired.py --watch
if ! python -c 'from a6_paired import dest,read; assert all(v["complete"] for v in read(dest/"paired.json").values())'; then
    bash a6_full.sh 4 || { python a6_paired.py; exit 1; }
    python a6_paired.py
fi
