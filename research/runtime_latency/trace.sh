#!/bin/bash
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
source ../baseline/env.sh
out="$VE_WORK/runtime-output"
export PREFIX_STEPS=9 CUDA_TRACE=1
nvidia-smi --id=0 --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -lms 200 > "$out/trace-gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
VE_SOURCE_OVERRIDE="$VE_WORK/multi-clearance-tree" bash research/runtime_latency/launch.sh trace-ref d480a5d2b0fe5fe6-dhgloa
VE_GRAM_LIBRARY="$out/build/gram.so" VE_LATERAL_LIBRARY="$out/build/lateral.so" bash research/runtime_latency/launch.sh trace-opt d480a5d2b0fe5fe6-dhgloa
