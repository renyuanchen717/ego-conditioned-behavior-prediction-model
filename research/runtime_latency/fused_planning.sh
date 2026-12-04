#!/bin/bash
set -eu
export VE_FUSED_ATTENTION=1 TRITON_CACHE_DIR=/root/autodl-tmp/ve-research/runtime-output/sub100-triton-cache
bash "$(dirname "$0")/async_planning.sh" "$1"
