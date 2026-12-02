#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/activate.sh
# CUDA 12.6 supports GCC 13; the Python/GDAL modules use GCC 14.
export CC=/opt/apps/gcc/13.2.0/bin/gcc
export CXX=/opt/apps/gcc/13.2.0/bin/g++
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export CPATH="/home1/apps/nvidia/Linux_aarch64/24.9/math_libs/12.6/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="/home1/apps/nvidia/Linux_aarch64/24.9/math_libs/12.6/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export FORCE_CUDA=1
# CUDA extensions also contain CPU kernels; avoid compiling duplicate CPU-only libraries.
export FORCE_ONLY_CUDA=1
# Vista's Grace Hopper GPU is SM90. Keep PTX for forward compatibility.
export TORCH_CUDA_ARCH_LIST='9.0+PTX'
export MAX_JOBS=4
python -m pip wheel --no-deps --no-build-isolation --wheel-dir external/wheels \
    external/build-sources/torch_cluster-1.6.3 \
    external/build-sources/torch_sparse-0.6.18 \
    external/build-sources/torch_spline_conv-1.2.2
