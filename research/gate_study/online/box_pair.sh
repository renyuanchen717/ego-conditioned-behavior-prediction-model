#!/bin/bash
# Stage isolated copies so the frozen planner remains reproducible.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
export RUN="$1" TOKENS="$2" WORKERS="${3:-2}" AUDIT="${AUDIT:-0}"
[[ $RUN =~ ^joint_compact_pair_[a-zA-Z0-9_]+$ && -n $TOKENS ]]
stage="$VE_WORK/$RUN/code"
mkdir -p "$stage"
cp launch.py run.py all_planner.py ../research_planner.py "$here/optimized_forecast.py" "$stage/"
patch --batch -d "$stage" -p0 < "$here/compact.patch"
python "$here/joint_stage.py" "$stage"
python "$here/box_pair_stage.py" "$stage" "${4:?arm}"
export JOINT_WEIGHTS="$VE_WORK/../WOMD_interaction/gate_study/joint_v1"
export PYTHONPATH="$stage:$here:$here/..:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
export RESEARCH_CONFIG="$stage/joint.json"
python "$stage/launch.py" >"$VE_WORK/$RUN.log" 2>&1
