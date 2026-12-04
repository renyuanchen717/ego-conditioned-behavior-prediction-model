#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
source ../baseline/env.sh
export ECP_ROOT="$VE_WORK/runtime-map-index" VE_OUTPUT="$VE_WORK/runtime-output/map-replay" RAD_OUTPUT="$VE_WORK/runtime-output/map-replay"
export VE_GRAM_LIBRARY="$VE_WORK/runtime-output/build/gram.so" VE_LATERAL_LIBRARY="$VE_WORK/runtime-output/build/lateral.so"
export PYTHONPATH="$PWD/research/interplan_ve:$PWD/planners/ve_hybrid/runtime:$PWD/third_party/tuplan_garage:$PWD/research:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
python research/runtime_latency/replay_map.py
