#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
out="$repo/../runtime-output"
tokens=(168c4e592f1b5984-s1 2d62c3139aa95007-s12 168c4e592f1b5984-s0 7bc92573f75d5a4c-dlgrom d480a5d2b0fe5fe6-dhgloa)
# Run a fresh baseline in reverse scenario order for a repeatability control.
VE_SOURCE_OVERRIDE="$repo/../multi-clearance-tree" bash research/runtime_latency/launch.sh repeat "${tokens[4]}" "${tokens[3]}" "${tokens[2]}" "${tokens[1]}" "${tokens[0]}"
export VE_GRAM_LIBRARY="$out/build/gram.so" VE_LATERAL_LIBRARY="$out/build/lateral.so"
bash research/runtime_latency/launch.sh validation "${tokens[@]}"
