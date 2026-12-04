#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
build="$repo/../runtime-output/build"
src="$repo/third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/simulation"
mkdir -p "$build"
for kernel in profile_gram lateral; do
    name=$kernel
    if [ "$name" = profile_gram ]; then name=gram; fi
    candidate=$(mktemp "$build/.$name.XXXXXX")
    trap 'rm -f "$candidate"' EXIT
    c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$src/$kernel.cpp" -o "$candidate"
    if [ -e "$build/$name.so" ]; then
        cmp "$candidate" "$build/$name.so"
    else
        chmod 755 "$candidate"
        ln "$candidate" "$build/$name.so"
    fi
    rm "$candidate"
    trap - EXIT
done
