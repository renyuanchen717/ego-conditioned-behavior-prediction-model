#!/bin/bash
set -eu
# Reuse the verified two-plan, six-relation policy and the same map and IDM settings.
export VE_PARALLEL_RELATION=1 VE_NATIVE_OVERLAP=1 VE_SCENE_PROCESS=1 VE_SCENE_OVERLAP=1 VE_SCENE_TF32=1
export VE_FORECAST_PLANS=2 VE_RELATION_TARGETS=6 VE_SCENE_MAP_RADIUS=80 VE_HOST_STAGE_TIMING=1 VE_IDM_LEADER_INTERVAL=6 VE_SPEED_FRACTIONS=0.4,1.0
bash "$(dirname "$0")/best_planning.sh" "$1"
