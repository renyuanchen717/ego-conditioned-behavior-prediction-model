#!/bin/bash
set -eu
export VE_SCENE_PROCESS=1 VE_SCENE_MAP_RADIUS=80 VE_SCENE_TF32=1
bash "$(dirname "$0")/compact_planning.sh" "$1"
