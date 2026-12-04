#!/bin/bash
set -eu
export VE_NATIVE_OVERLAP=1 VE_RELATION_TARGETS=4 VE_SCENE_MAP_RADIUS=65 VE_SCENE_ACTORS=16
bash "$(dirname "$0")/packed_planning.sh" "$1"
