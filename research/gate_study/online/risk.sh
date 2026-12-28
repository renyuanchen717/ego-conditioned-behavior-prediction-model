#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
export RUN="$1" TOKENS="$2" WORKERS="${3:-2}" AUDIT=0
arm="$4"
[[ "$RUN" == "risk_${arm}_"* && -n "$TOKENS" ]]
export A2_WEIGHTS="$VE_WORK/../WOMD_interaction/gate_study/residual_247"
stage="$VE_WORK/$RUN/code"
python "$here/risk_stage.py" "$stage" "$arm" "${5:-0.05}"
export PYTHONPATH="$stage:$here:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
export RESEARCH_CONFIG="$stage/experiment.json"
python "$stage/launch.py" >"$VE_WORK/$RUN.log" 2>&1
