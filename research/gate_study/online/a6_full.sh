#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
export RUN=joint_compact_a6_full1 WORKERS="${1:-12}"
unset TOKENS AUDIT PREFIX_STEPS A2_VERIFY_COMPACT REPLAY_FIRST INTERVENTION PROFILE_BATCH
stage="$VE_WORK/$RUN/code"
export JOINT_WEIGHTS="$VE_WORK/../WOMD_interaction/gate_study/joint_v1"
if [[ ! -f "$stage/SHA256SUMS" ]]; then
    mkdir -p "$stage"
    cp launch.py run.py all_planner.py ../research_planner.py "$here/optimized_forecast.py" "$stage/"
    cp "$here"/../{joint,joint_fast,novel,novel_eval,audit,mode_coverage}.py "$JOINT_WEIGHTS/../a6_v1/candidate.pt" "$stage/"
    patch --batch -d "$stage" -p0 < "$here/compact.patch"
    python "$here/joint_stage.py" "$stage"
    python "$here/a6_stage.py" "$stage"
    (cd "$stage" && sha256sum *.py joint.json candidate.pt > SHA256SUMS)
fi
(cd "$stage" && sha256sum -c SHA256SUMS)
export PYTHONPATH="$stage:$here:$here/..:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
export RESEARCH_CONFIG="$stage/joint.json"
python "$stage/launch.py" >>"$VE_WORK/$RUN.log" 2>&1
