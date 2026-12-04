#!/bin/bash
set -eu
source /root/autodl-tmp/ve-research/baseline/env.sh
repo=$(cd "$(dirname "$0")/../.." && pwd)
out="$VE_WORK/runtime-output"
export VE_GRAM_LIBRARY="$out/build/gram.so" VE_LATERAL_LIBRARY="$out/build/lateral.so"
export VE_IDM_LIBRARY="$out/idm-build/idm.so" VE_PATH_LIBRARY="$out/idm-build/idm.so"
VE_ROLLOUT_LIBRARY=$(bash "$repo/research/runtime_latency/build_rollout.sh")
export VE_ROLLOUT_LIBRARY
bash "$repo/research/runtime_latency/launch.sh" "$1" 7bc92573f75d5a4c-dlgrom 2d62c3139aa95007-s12 d480a5d2b0fe5fe6-dhgloa
