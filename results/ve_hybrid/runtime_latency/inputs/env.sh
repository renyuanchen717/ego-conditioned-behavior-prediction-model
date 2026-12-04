export VE_WORK=/root/autodl-tmp/ve-research
export ECP_ROOT=/root/autodl-tmp/repos/ve-hybrid
export INTERPLAN_ROOT=/root/autodl-tmp/repos/interPlan
export NUPLAN_DEVKIT_ROOT=$VE_WORK/nuplan NDPNET_ROOT=$VE_WORK/ndp M2I_ROOT=$VE_WORK/m2i
export NDPNET_CHECKPOINT=$VE_WORK/weights/NDPNet.ckpt M2I_CHECKPOINT=$VE_WORK/weights/model.25.bin ERD6_CHECKPOINT=$ECP_ROOT/checkpoints/erd6/conditional_best.pt
export PATH=$VE_WORK/env/bin:$PATH LD_LIBRARY_PATH=$VE_WORK/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NUPLAN_DATA_ROOT=/root/autodl-tmp/datasets/nuplan
export NUPLAN_MAPS_ROOT=$NUPLAN_DATA_ROOT/maps NUPLAN_DB_ROOT=$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/test
export NUPLAN_EXP_ROOT=$VE_WORK/baseline
export PYTHONPATH=$ECP_ROOT/planners/ve_hybrid/runtime:$VE_WORK/backend:$NUPLAN_DEVKIT_ROOT:$INTERPLAN_ROOT:$VE_WORK/garage
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HYDRA_FULL_ERROR=1 MPLCONFIGDIR=$VE_WORK/tmp/mpl TMPDIR=$VE_WORK/tmp
