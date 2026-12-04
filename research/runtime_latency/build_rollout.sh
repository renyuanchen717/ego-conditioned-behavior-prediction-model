#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
dir="$repo/../runtime-output/three-plan-build"
source="$repo/third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/simulation/rollout.cpp"
mkdir -p "$dir"
temp=$(mktemp "$dir/.rollout.XXXXXXXX")
trap 'rm -f "$temp"' EXIT
g++ -O3 -std=c++17 -ffp-contract=off -fPIC -shared "$source" -o "$temp"
digest=$(sha256sum "$temp" | cut -d' ' -f1)
target="$dir/rollout-$digest.so"
if ! ln "$temp" "$target" 2>/dev/null; then cmp "$temp" "$target"; fi
echo "$target"
