#!/usr/bin/env bash
# Run from an isolated checkout next to the frozen checkout and the existing VE_WORK assets.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
work=$(cd .. && pwd)
source "$work/baseline/env.sh"
frozen="$work/multi-clearance-tree"
test "$(git -C "$frozen" rev-parse HEAD)" = e037fad8d0b79d6bc875db194c53ab4bea9e4dc2
out="$work/runtime-output"
label=${1:?specify an unused output prefix}
tokens=(7bc92573f75d5a4c-dlgrom 2d62c3139aa95007-s12 d480a5d2b0fe5fe6-dhgloa)
export PREFIX_STEPS=12 VE_TRACK_THREADS=4
export VE_BUILD_DIR="$out/$label-build"
bash research/runtime_latency/build.sh
run_panel() { bash research/runtime_latency/launch.sh "$label-$1" "${tokens[@]}"; }
( unset VE_PROPOSAL_AUDIT VE_PAIR_FORECAST VE_TRACK_AUDIT VE_GRAM_LIBRARY VE_LATERAL_LIBRARY
  export VE_SOURCE_OVERRIDE="$frozen"; run_panel baseline )
export VE_PROPOSAL_DIR="$out/$label-inputs"
( export VE_SOURCE_OVERRIDE="$frozen" VE_PROPOSAL_AUDIT=record VE_PAIR_FORECAST=1; run_panel record )
export VE_GRAM_LIBRARY="$VE_BUILD_DIR/gram.so" VE_LATERAL_LIBRARY="$VE_BUILD_DIR/lateral.so"
export VE_SOURCE_OVERRIDE="$repo"
( export VE_PROPOSAL_AUDIT=replay VE_PAIR_FORECAST=1; run_panel replay )
( unset VE_PROPOSAL_AUDIT VE_PAIR_FORECAST VE_TRACK_AUDIT; run_panel fast )

python research/runtime_latency/verify_exact.py "$out/$label-record" "$out/$label-replay"
