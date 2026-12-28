# WOMD interaction feature cache

This directory contains the cache preparation code used with the A2_all and A6 research scripts. Use a separate workspace for regeneration. The extraction stage rewrites split manifests, and existing feature files are reused without checking their provenance.

The source layout is `$SCRATCH/projects/WOMD/v1.3.1/uncompressed/scenario`. Scripts write to `$SCRATCH/projects/WOMD_interaction`. The data and official relation labels must be provided separately. The Waymo Scenario protobuf Python module, torch-geometric, NDPNet, M2I and project runtime must be importable. See [data conventions](../DATASET.md) for the split key and selection rule. The historical calibration is included so extraction can run without fitting a new threshold.

Run from the repository root after activating the environment and setting the checkpoint variables in setup/activate.sh.

```bash
export ECP_ROOT="$PWD"
export WOMD_CACHE_CODE="$PWD/research/gate_study/womd_cache"
export RAD_OUTPUT="$SCRATCH/projects/WOMD_interaction"
export ERD6_DATA_ROOT="$RAD_OUTPUT"
export PYTHONPATH="$PWD/src:$PWD/runtime:$WOMD_CACHE_CODE:${PYTHONPATH:-}"
mkdir -p "$RAD_OUTPUT"
python "$WOMD_CACHE_CODE/extract.py"
python "$WOMD_CACHE_CODE/materialize.py"
python "$WOMD_CACHE_CODE/make_cache.py" --smoke
python "$WOMD_CACHE_CODE/make_cache.py" --workers 12
```

For the optional mixed-pair M2I workflow, copy [the relation scripts](../m2i_relation/) into `$RAD_OUTPUT/m2i_relation`, supply trusted training.pickle and validation.pickle there, and run prepare.py before training. Keep WOMD_CACHE_CODE exported when using the relation encoder. Historical checkpoints for these external models are separate from the A2_all and A6 heads.

waymo_features.py adapts NDPNet's dataset conversion code for the frozen cache. Its original copyright notice and [Apache 2.0 license](../../../third_party/licenses/NDPNet-Apache-2.0.txt) apply.
