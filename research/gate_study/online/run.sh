#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
export RUN="$1" TOKENS="$2" WORKERS="${3:-3}" AUDIT="${AUDIT:-0}"
[[ $RUN == a2_* && -n $TOKENS ]]
export A2_WEIGHTS="$VE_WORK/../WOMD_interaction/gate_study/residual_247"
export PYTHONPATH="$here:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
export RESEARCH_CONFIG="$here/a2.json"
python launch.py >"$VE_WORK/$RUN.log" 2>&1
