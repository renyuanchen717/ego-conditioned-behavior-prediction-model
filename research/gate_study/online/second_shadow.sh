#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
export RUN=joint_compact_second_shadow1 WORKERS=6 PREFIX_STEPS=20
export TOKENS=$(python "$here/box_cases.py")
[[ -n $TOKENS ]]
unset AUDIT A2_VERIFY_COMPACT REPLAY_FIRST INTERVENTION PROFILE_BATCH
src="$VE_WORK/joint_compact_a6_full1/code"
stage="$VE_WORK/$RUN/code"
mkdir -p "$stage"
(cd "$src" && sha256sum -c SHA256SUMS && cp *.py joint.json candidate.pt "$stage/")
cp launch.py "$here/second_shadow.py" "$stage/"
export JOINT_WEIGHTS="$VE_WORK/../WOMD_interaction/gate_study/joint_v1"
export PYTHONPATH="$stage:$here:$here/..:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
export RESEARCH_CONFIG="$stage/joint.json" SECOND_MODE_FIT="$VE_WORK/planner_comparison_v1/second_mode.json"
python "$stage/second_shadow.py" "$stage"
python "$stage/launch.py" >"$VE_WORK/$RUN.log" 2>&1
