# Source this file from bash: source setup/activate.sh
module load gcc/14.2.0 python3/3.11.8 gdal/3.11.3 cuda/12.6
export ECP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ECP_ROOT/.venv/bin/activate"
export NDPNET_ROOT="$ECP_ROOT/external/NDPNet"
export M2I_ROOT="$ECP_ROOT/external/M2I"
export NDPNET_CHECKPOINT="$ECP_ROOT/external/weights/NDPNet.ckpt"
export M2I_CHECKPOINT="$ECP_ROOT/external/weights/m2i.relation.v2v/model_save/model.25.bin"
export NUPLAN_DEVKIT_ROOT="$ECP_ROOT/external/nuplan-devkit"
export INTERPLAN_ROOT="$ECP_ROOT/external/interPlan"
export NUPLAN_DATA_ROOT="$ECP_ROOT/../nuplan"
export NUPLAN_DB_ROOT="$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/test"
export NUPLAN_MAPS_ROOT="$NUPLAN_DATA_ROOT/maps"
export PYTHONPATH="$ECP_ROOT/src:$NDPNET_ROOT:$NUPLAN_DEVKIT_ROOT:$INTERPLAN_ROOT:$ECP_ROOT/third_party/tuplan_garage:$M2I_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ECP_ROOT/.venv/cache/matplotlib}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ECP_ROOT/.venv/cache/pip}"
