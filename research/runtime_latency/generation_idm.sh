#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
script="$PWD/research/runtime_latency/replay_generation.py"
source ../baseline/env.sh
for tree in runtime-idm; do
    export ECP_ROOT="$VE_WORK/$tree" RESEARCH_REPO="$VE_WORK/$tree" VE_OUTPUT="$VE_WORK/runtime-output/replay-$tree"
    export RAD_OUTPUT="$VE_OUTPUT" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
    export PYTHONPATH="$ECP_ROOT/planners/ve_hybrid/runtime:$VE_WORK/backend:$VE_WORK/nuplan:$INTERPLAN_ROOT:$ECP_ROOT/research:$ECP_ROOT/third_party/tuplan_garage"
    mkdir "$VE_OUTPUT"
    export VE_IDM_LIBRARY="$VE_WORK/runtime-output/idm-build/idm.so" VE_PATH_LIBRARY="$VE_WORK/runtime-output/idm-build/idm.so"
    export VE_GRAM_LIBRARY="$VE_WORK/runtime-output/build/gram.so" VE_LATERAL_LIBRARY="$VE_WORK/runtime-output/build/lateral.so"
    if [ "$tree" = runtime-interpolation ]; then export VE_PATH_LIBRARY="$VE_WORK/runtime-output/path-build/path.so"; fi
    python "$script"
done
