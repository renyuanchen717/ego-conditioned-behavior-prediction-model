# Setup

Use Linux/CUDA. The reference environment used Python 3.11, two RTX 4090 GPUs, the nuPlan devkit and InterPlan checkouts below. Install PyTorch/PyG and their compiled extensions following NDPNet's instructions; install nuPlan and InterPlan's dependencies. This is not a fully pinned dependency lockfile.

| Dependency | Evaluated revision |
|---|---|
| NDPNet | 814544e98171f2bd1e27e63f99aa4ba6794f05ab |
| M2I | a0ac39245216c678cfd39dcbca6f121cc3d59da9 |
| nuPlan devkit | e9241677997dd86bfc0bcd44817ab04fe631405b |
| InterPlan | a85024a48935c92ec0d7c2a8cc2e583d01514469 |
| tuPlan Garage candidate base | b51d5d04fac1bd4389653b9ab2ff73ea88f435a3 |

M2I requires its `utils_cython` extension compiled in the active Python environment. The renamed relation modules in `planners/*/m2i_vendor` preserve the deployed adapter and are provided under M2I's MIT license. The vendored prediction/scoring PDM implementation is separate from the official tuPlan Garage candidate base.

```bash
export NDPNET_ROOT=/path/to/NDPNet
export NDPNET_CHECKPOINT=/path/to/NDPNet.ckpt
export M2I_ROOT=/path/to/M2I
export M2I_CHECKPOINT=/path/to/model.25.bin
export NUPLAN_DEVKIT_ROOT=/path/to/nuplan-devkit
export INTERPLAN_ROOT=/path/to/interPlan
export NUPLAN_MAPS_ROOT=/path/to/maps
export NUPLAN_DB_ROOT=/path/to/nuplan/dbs
export PYTHONPATH="$NDPNET_ROOT:$NUPLAN_DEVKIT_ROOT:$INTERPLAN_ROOT:$PYTHONPATH"
pip install -r requirements.txt
pip install -e .
python scripts/verify_checkpoints.py --ndpnet "$NDPNET_CHECKPOINT" --m2i "$M2I_CHECKPOINT"
```

Optional `ERD6_CHECKPOINT` overrides the bundled conditional checkpoint. Use only the recorded artifact to reproduce the tables. The manifests specify exact scenario identities; native DBs must be acquired separately. The runner finds one DB matching each log name beneath `--db-root`.

Use `--limit 1 --dry-run` to inspect commands. Removing `--dry-run` starts simulation. `--gpus 0,1` uses one worker per GPU. Failed scenarios are recorded separately and never counted as completed metrics. No runtime is started on import.
