#!/bin/bash
set -eu
export VE_PROFILE_CHOLESKY=1 VE_TTC_REUSE=1 VE_RELATION_MAP_CACHE=1
bash "$(dirname "$0")/three_planning.sh" "$@"
