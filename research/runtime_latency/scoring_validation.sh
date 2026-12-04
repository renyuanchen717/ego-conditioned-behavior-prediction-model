#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
source ../baseline/env.sh
out="$VE_WORK/runtime-output"
export VE_GRAM_LIBRARY="$out/build/gram.so" VE_LATERAL_LIBRARY="$out/build/lateral.so"
bash research/runtime_latency/launch.sh scoring 168c4e592f1b5984-s1 2d62c3139aa95007-s12 168c4e592f1b5984-s0 7bc92573f75d5a4c-dlgrom d480a5d2b0fe5fe6-dhgloa
python research/runtime_latency/validate_steps.py "$out/repeat" "$out/scoring" > "$out/scoring-parity.json"
python - "$out/scoring-parity.json" <<'PY'
import sys,json
r=json.load(open(sys.argv[1]))
print(r,flush=True)
assert all(r['mismatches'][k]==0 for k in ('selected','candidates','nearfield_cv_safe','collision_times_s','ttc_times_s','multi_metrics')), 'Investigate diagnostic difference'
PY
bash research/runtime_latency/trace.sh > "$out/trace.log" 2>&1
bash research/runtime_latency/evaluate.sh smoke
bash research/runtime_latency/evaluate.sh full
python research/runtime_latency/quality.py "$out/scoring-interplan80" "$VE_WORK/experiments/multiple-clearances/verified_summary.json"
export ECP_ROOT="$repo" PYTHONDONTWRITEBYTECODE=1
python research/runtime_latency/test14.py
