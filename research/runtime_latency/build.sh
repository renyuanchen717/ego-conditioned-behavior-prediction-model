#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
build="${VE_BUILD_DIR:-$repo/../runtime-output/exact-decision-build}"
mkdir -p "$build"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$repo/third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/simulation/profile_gram.cpp" -o "$build/gram.so"
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$repo/third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/simulation/lateral.cpp" -o "$build/lateral.so"
