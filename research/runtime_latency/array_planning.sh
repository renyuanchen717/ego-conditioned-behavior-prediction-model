#!/bin/bash
set -eu
export VE_ARRAY_REFERENCE=1 VE_RELATION_TARGETS=3 VE_SCENE_MAP_RADIUS=55 VE_SCENE_ACTORS=10
bash "$(dirname "$0")/geometry_planning.sh" "$1"
