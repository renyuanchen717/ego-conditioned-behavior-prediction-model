#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d=third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner
target=../runtime-output/idm-build/idm.so
mkdir -p "$(dirname "$target")"
tmp=$(mktemp "$(dirname "$target")/.compile.XXXXXX")
trap 'rm -f "$tmp"' EXIT
c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC "$d/proposal/rollout_idm.cpp" "$d/utils/path_interpolate.cpp" -o "$tmp"
if [ -f "$target" ]; then cmp "$tmp" "$target"; else chmod 755 "$tmp"; ln "$tmp" "$target"; fi
