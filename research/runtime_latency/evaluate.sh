#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/../baseline/env.sh"
export ECP_ROOT="$repo" RESEARCH_REPO="$repo" PYTHONDONTWRITEBYTECODE=1
out="$VE_WORK/runtime-output"
export VE_GRAM_LIBRARY="$out/build/gram.so" VE_LATERAL_LIBRARY="$out/build/lateral.so"
python "$repo/research/interplan_ve/evaluate.py" "$repo/research/interplan_ve/multi_clearance.json" "$out/scoring-interplan80" --phase "$1"
