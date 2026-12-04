#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
source ../baseline/env.sh
export ECP_ROOT="$PWD" VE_OUTPUT="$VE_WORK/runtime-output/sub100-ttc-check" RAD_OUTPUT="$VE_WORK/runtime-output/sub100-ttc-check"
export VE_GRAM_LIBRARY="$VE_WORK/runtime-output/build/gram.so" VE_LATERAL_LIBRARY="$VE_WORK/runtime-output/build/lateral.so"
export PYTHONPATH="$PWD/research/interplan_ve:$PWD/planners/ve_hybrid/runtime:$PWD/third_party/tuplan_garage:$PWD/research:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$VE_OUTPUT"
VE_COMPARE_LIBRARY=$(bash research/runtime_latency/build_rollout.sh)
export VE_COMPARE_LIBRARY
VE_KERNEL_PATH="$VE_OUTPUT/broadphase.so"
export VE_KERNEL_PATH
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC research/runtime_latency/broadphase.cpp -o "$VE_KERNEL_PATH"
python research/runtime_latency/check_ttc_broadphase.py
