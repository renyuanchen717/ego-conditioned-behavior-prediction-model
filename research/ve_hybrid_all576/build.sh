source env.sh
module load boost/1.86.0 eigen/3.4.0 cmake/3.29.5 ninja/1.12.1
set -e
bash "$ECP_ROOT/research/runtime_latency/build.sh"
cmake -S . -B "$VE_WORK/build" -G Ninja -DPython_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build "$VE_WORK/build" --target vec_qmdp_closed_planner --parallel 24
