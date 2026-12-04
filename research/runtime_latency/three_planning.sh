#!/bin/bash
set -eu
source /root/autodl-tmp/ve-research/baseline/env.sh
repo=$(cd "$(dirname "$0")/../.." && pwd)
out="$VE_WORK/runtime-output"
export VE_GRAM_LIBRARY="$out/build/gram.so" VE_LATERAL_LIBRARY="$out/build/lateral.so"
export VE_IDM_LIBRARY="$out/idm-build/idm.so" VE_PATH_LIBRARY="$out/idm-build/idm.so"
p="$repo/third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/simulation"
mkdir -p "$out/three-plan-build"
g++ -O3 -std=c++17 -ffp-contract=off -fPIC -shared "$p/rollout.cpp" -o "$out/three-plan-build/rollout-$$.so"
export VE_ROLLOUT_LIBRARY="$out/three-plan-build/rollout-$$.so"
bash "$repo/research/runtime_latency/launch.sh" "$1" 7bc92573f75d5a4c-dlgrom 2d62c3139aa95007-s12 d480a5d2b0fe5fe6-dhgloa
