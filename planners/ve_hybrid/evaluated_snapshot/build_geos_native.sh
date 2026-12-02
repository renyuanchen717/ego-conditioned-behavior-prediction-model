#!/usr/bin/env bash
set -euo pipefail
R=/mnt/d/nuPlan/VE_hybrid
T=/tmp/ve_hybrid_native_build
mkdir -p "$T/source/external" "$T/deps"
cp -a "$R/source/external/geos" "$T/source/external/"
cp -a "$R/source/external/vamp" "$T/source/external/"
cp -a "$R/source/include" "$T/source/"
cp -a "$R/conda_pkgs/eigen-5.0.1-h19c2612_3" "$T/deps/eigen"
export LD_LIBRARY_PATH=$R/deps/lib:${LD_LIBRARY_PATH:-}
CM=$R/build_env/bin/cmake
$CM -S "$T/source/external/geos" -B "$T/geos_build" -DEigen3_DIR="$T/deps/eigen/share/eigen3/cmake" -DCMAKE_INSTALL_PREFIX="$R/native" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-O3 -mavx2 -mfma -msse4.1 -msse4.2 -march=native -fPIC'
$CM --build "$T/geos_build" -j 24
$CM --install "$T/geos_build"
