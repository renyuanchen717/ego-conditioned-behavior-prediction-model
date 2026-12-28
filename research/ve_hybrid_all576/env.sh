export AROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VE_WORK="$(realpath "$AROOT/../../../A576work")"
source "$VE_WORK/../ECP/setup/activate.sh"
export ECP_ROOT="$(realpath "$VE_WORK/../All576")"
export RESEARCH_REPO="$ECP_ROOT"
export ERD6_CHECKPOINT="$VE_WORK/../WOMD_interaction/run_30epochs/best.pt"
export VE_BUILD_DIR="$VE_WORK/kernels" VE_TRACK_THREADS=4
export PYTHONPATH="$AROOT:$ECP_ROOT/research:$ECP_ROOT/src:$ECP_ROOT/runtime:$ECP_ROOT/third_party/tuplan_garage:$ECP_ROOT/planners/ve_hybrid/source:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VE_GRAM_LIBRARY="$VE_BUILD_DIR/gram.so" VE_LATERAL_LIBRARY="$VE_BUILD_DIR/lateral.so"
export RESEARCH_CONFIG="$ECP_ROOT/research/ve_hybrid_all576/configs/all576.json"
export LOCAL_M2I="$VE_WORK/../WOMD_interaction/m2i_relation" HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
