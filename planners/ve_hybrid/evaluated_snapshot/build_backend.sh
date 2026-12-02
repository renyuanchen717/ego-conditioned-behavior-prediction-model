#!/usr/bin/env bash
set -euo pipefail
R=/mnt/d/nuPlan/VE_hybrid
export LD_LIBRARY_PATH=$R/deps/lib:${LD_LIBRARY_PATH:-}
CM=$R/conda_pkgs/cmake-3.31.8-hc85cc9f_0/bin/cmake
PY=/home/rc55937/miniconda3/envs/reactsim
EIGEN=$(echo $R/conda_pkgs/eigen-*/share/eigen3/cmake)
$CM -S "$R/source" -B "$R/build" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$R/build/lib" -DCMAKE_CXX_FLAGS="-I$R/geos_build/include" -DGEOS_ROOT="$R/native" -DEigen3_DIR="$EIGEN" -DBoost_NO_BOOST_CMAKE=ON -DBOOST_ROOT="$R/deps" -DBOOST_INCLUDEDIR="$R/deps/include" -DBOOST_LIBRARYDIR="$R/deps/lib" -DPYTHON_EXECUTABLE="$PY/bin/python" -DPYTHON_LIBRARY="$PY/lib/libpython3.11.so" -DPYTHON_INCLUDE_DIR="$PY/include/python3.11" -DVEC_QMDP_LTO=OFF
$CM --build "$R/build" --target vec_qmdp_closed_planner -j 8
cp "$R/build/lib/vec_qmdp_closed_planner.so" "$R/source/python_planner/vec_qmdp_closed_planner.so"
