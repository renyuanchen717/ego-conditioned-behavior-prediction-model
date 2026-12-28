#!/bin/bash
# Reuse the exact A2 InterPlan adapter. Smoke-test two manifest rows before the dedicated run.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
export RUN=a2_compact_test14_v1
unset TOKENS AUDIT PREFIX_STEPS A2_VERIFY_COMPACT REPLAY_FIRST INTERVENTION PROFILE_BATCH
stage="$VE_WORK/$RUN/code"
mkdir -p "$stage"
exec 8>"$VE_WORK/$RUN/driver.lock"
flock -n 8
if [[ ! -f "$stage/SHA256SUMS" ]]; then
    if [[ -e "$VE_WORK/a2_compact_inter80_v1/code/optimized_forecast.py" ]]; then
        cp "$VE_WORK/a2_compact_inter80_v1/code/"*.py "$stage/"
    else
        cp launch.py run.py all_planner.py ../research_planner.py "$here/optimized_forecast.py" "$stage/"
        patch --batch -d "$stage" -p0 < "$here/compact.patch"
    fi
    cp "$here/head.py" "$here/a2.json" "$VE_WORK/../WOMD_interaction/gate_study/residual_247/"{rank,offset}.pt "$stage/"
    python - "$stage" <<'PY'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1])
ref={'method': 'A2_all', 'm2i': False, 'weights': {'rank': '4a12ee38189d20b05b8770f1e656d65cc8e4cac08b77380eed7ac3c86db82303', 'offset': 'e27ed95ce217e9168b3908f2deb7b95f7b3890d2dc4e1a5b03b9888bc3129cf4'}}
for k,v in ref['weights'].items():assert hashlib.sha256((p/(k+'.pt')).read_bytes()).hexdigest()==v
f=p/'launch.py'
s=f.read_text().replace('signature=None',"import hashlib\nsignature=hashlib.sha256((root/'SHA256SUMS').read_bytes()).hexdigest()")
assert s.count('def run(job):')==1
s=s.replace('def run(job):',"""jobs=[j for j in jobs if j[0]=='test14hard_reactive']
assert len(jobs)==272
if 'pilot' in sys.argv:jobs=jobs[:2]
def run(job):""")
f.write_text(s)
PY
    (cd "$stage" && sha256sum *.py *.pt a2.json > SHA256SUMS)
fi
(cd "$stage" && sha256sum -c SHA256SUMS)
export A2_WEIGHTS="$stage" RESEARCH_CONFIG="$stage/a2.json"
export PYTHONPATH="$stage:$here:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
log="$VE_WORK/$RUN.log"
WORKERS=2 python "$stage/launch.py" pilot >>"$log" 2>&1
echo "Pilot passed. Waiting for A6 scheduler." >>"$log"
if [[ -e "$VE_WORK/joint_compact_a6_full1/scheduler.lock" ]]; then flock -s "$VE_WORK/joint_compact_a6_full1/scheduler.lock" true; fi
WORKERS=10 python "$stage/launch.py" >>"$log" 2>&1 || WORKERS=3 python "$stage/launch.py" >>"$log" 2>&1
