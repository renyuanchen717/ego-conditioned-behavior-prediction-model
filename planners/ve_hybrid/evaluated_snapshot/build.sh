#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/d/nuPlan/VE_hybrid
ENV=$ROOT/build_env
export PATH=$ENV/bin:$PATH
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
cmake -S "$ROOT/source/external/geos" -B "$ROOT/geos_build" -DCMAKE_INSTALL_PREFIX="$ROOT/native" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_BENCHMARKS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-O3 -mavx2 -mfma -msse4.1 -msse4.2 -march=native -fPIC'
cmake --build "$ROOT/geos_build" -j 12
cmake --install "$ROOT/geos_build"
PY=/home/rc55937/miniconda3/envs/reactsim
cmake -S "$ROOT/source" -B "$ROOT/build" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$ROOT/build/lib" -DCMAKE_CXX_FLAGS="-I$ROOT/native/include" -DGEOS_ROOT="$ROOT/native" -DCMAKE_PREFIX_PATH="$ENV" -DPYTHON_EXECUTABLE="$PY/bin/python" -DPYTHON_LIBRARY="$PY/lib/libpython3.11.so" -DPYTHON_INCLUDE_DIR="$PY/include/python3.11" -DVEC_QMDP_LTO=OFF
cmake --build "$ROOT/build" --target vec_qmdp_closed_planner -j 8
cp "$ROOT/build/lib/vec_qmdp_closed_planner.so" "$ROOT/source/python_planner/vec_qmdp_closed_planner.so"
