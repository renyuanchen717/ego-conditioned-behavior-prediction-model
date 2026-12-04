#!/bin/bash
set -eu
source /root/autodl-tmp/ve-research/baseline/env.sh
export ECP_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export ECP_ROOT="${VE_SOURCE_OVERRIDE:-$ECP_ROOT}"
export RESEARCH_REPO="$ECP_ROOT" RESEARCH_CONFIG="$ECP_ROOT/research/interplan_ve/multi_clearance.json"
export PYTHONPATH="$ECP_ROOT/planners/ve_hybrid/runtime:$VE_WORK/backend:$VE_WORK/nuplan:$INTERPLAN_ROOT:$ECP_ROOT/research:$ECP_ROOT/third_party/tuplan_garage"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
python three_cases.py "$@"
