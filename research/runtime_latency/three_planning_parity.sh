#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
source ../baseline/env.sh
export ECP_ROOT="$PWD" VE_OUTPUT="$VE_WORK/runtime-output/three-plan-check" RAD_OUTPUT="$VE_WORK/runtime-output/three-plan-check"
export VE_GRAM_LIBRARY="$VE_WORK/runtime-output/build/gram.so" VE_LATERAL_LIBRARY="$VE_WORK/runtime-output/build/lateral.so"
export PYTHONPATH="$PWD/research/interplan_ve:$PWD/planners/ve_hybrid/runtime:$PWD/third_party/tuplan_garage:$PWD/research:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$VE_OUTPUT"
VE_COMPARE_LIBRARY=$(bash research/runtime_latency/build_rollout.sh)
export VE_COMPARE_LIBRARY
python research/runtime_latency/three_planning_parity.py
