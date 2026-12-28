#!/bin/bash
set -eu
cd "$(dirname "$0")"
dest="${RAD_OUTPUT:?Set RAD_OUTPUT to absolute WOMD_interaction directory}/gate_study/joint_v1"
mkdir -p "$dest"
nvcc -ccbin /usr/bin/g++ -arch=sm_90 --fmad=false -O3 -Xcompiler -fPIC -shared plan_features.cu -o "$dest/features.so"
# Seven auxiliary slots, six originals, one CUDA warp per trajectory.
sed -e 's/extra+=row\*320/extra+=row*560/g;s/label\[10\]/label[13]/g;s/i<4;i++/i<7;i++/g;s/k+=320/k+=416/g;s/rows,320/rows,416/g' novel_select.cu > "$dest/selector7.cu"
nvcc -ccbin /usr/bin/g++ -arch=sm_90 --fmad=false -O3 -Xcompiler -fPIC -shared "$dest/selector7.cu" -o "$dest/selector7.so"
