# VE-hybrid

Completed research integration of Vec-QMDP candidates/reward with E-NDPNet predictions.
Test14-hard reactive: 272/272. InterPlan: 80/80. No active evaluation is launched by this release.

## Sources
- Paper: https://arxiv.org/html/2602.08334v2
- Official code: https://github.com/SII-BoluoMonster/VecQMDP/tree/Reactive
- Pinned Reactive commit: 1bad54337e05f6e39c0227f7257b430d62ca3b38

## Workflow
1. Build observation-only history/map context. Frozen NDPNet computes six modes and probabilities for observed agents.
2. The official Vec-QMDP C++ belief tree uses this native prior, its official macro-actions, reference paths, IDM/Stanley rollout and reward. No Flow Planner or PDM scorer is used.
3. The official trajectory optimizer generates and tracks its proposals. Each optimization worker has 72 proposals under the checked-in settings; eight workers can generate 576 proposals per planning step.
4. Each full published ego proposal is transformed from the planner's fixed world-axis origin to the prediction model's current scene origin. It supplies the complete 8-second ego future to E-NDPNet.
5. M2I classifies direction of interaction from online observations. ERD-6 supplies six modes/probabilities for ego-influenced reactors; all other predicted agents retain native NDPNet six modes/probabilities. No future ground truth is supplied. Static objects remain static; objects unsupported by neural input use an explicit CV fallback.
6. Official importance sampling and cross-scenario reward evaluate each proposal under its own conditional response. Original reward weights, feasibility/offset selection and emergency logic remain in effect.
7. The official optimizer selects and publishes the trajectory to the standard nuPlan closed-loop controller.

## Important distinctions
- This is VE-hybrid, not an official Vec-QMDP reproduction. Its belief-tree prior is unconditional; candidate-specific conditioning occurs in the trajectory optimization evaluation. The complete search tree is not rerun for each conditional response.
- The official Reactive source has 8-second generated trajectories, but CROSS_EVALUATION_LEN=21 at 0.2 seconds (4 seconds). Preserve this setting rather than replacing it with an earlier PDM scoring configuration.
- Initial correctness implementation evaluates each candidate using the existing SIMD reward kernel and keeps that candidate's reward. It repeats work in other SIMD lanes. Its runtime is not the paper's reported runtime and must be measured before claiming efficiency.
- The official scorer tracks only the first 4 seconds. Conditioning uses the full 8-second published reference, not a padded 4-second tracked prefix. The official final emergency-brake path can differ from the reference used for conditioning. The official mechanism is preserved; an emergency-plan fixed-point iteration is not added silently.
- M2I relation outputs are inferred, not causal labels or oracle intervention evidence. Predictions are independent per-agent mixtures; official scenario sampling constructs the exogenous rollout belief.
- 80 future 10 Hz predictions become 40 future 5 Hz points plus the current observed state. Remaining array entries repeat the terminal state for SIMD padding.


## Package and reproducibility

- `source/`: evaluated modified Vec-QMDP C++ core and Python utilities, under upstream MIT license.
- `evaluated_snapshot/`: exact local runtime, build and reporting scripts used for the reported runs. These intentionally retain historical absolute paths; they are provenance, not portable launch commands.
- `runtime/`: portable import adapter and unchanged planner/prediction logic (only the input-helper import changes).
- `prepare_upstream.py`: retrieves external build dependencies from the pinned official commit; no binary is included.
- `../../results/ve_hybrid/` from the repository root is `results/ve_hybrid/`: aggregate metrics, protocols, completion state and scenario IDs. DB paths are historical references, not included data.
- `checks/`: existing integration checks. Packaged Python syntax is checked; a clean-machine build and end-to-end rerun have NOT been performed.

### Environment and build

Use Linux/WSL, the existing repository E-NDPNet environment, nuPlan-devkit and InterPlan; install upstream C++ dependencies (CMake, Boost/Python/Numpy, GEOS, Eigen and bundled external dependencies). See `source/CMakeLists.txt` and the evaluated build scripts for exact options. Run `python planners/ve_hybrid/prepare_upstream.py`, build static PIC GEOS from `source/external/geos`, then configure/build target `vec_qmdp_closed_planner`. Put the resulting `.so` in `source/python_planner/`. Do not copy prebuilt machine-specific binaries from unrelated environments.

Set `NDPNET_ROOT`, `NDPNET_CHECKPOINT`, `M2I_CHECKPOINT`, `ERD6_CHECKPOINT`, `VE_OUTPUT`, `NUPLAN_DATA_ROOT`, and `NUPLAN_MAPS_ROOT`. ERD-6 uses the existing repository `checkpoints/erd6/conditional_best.pt`; NDPNet/M2I assets follow the repository's existing acquisition instructions. VE-hybrid introduces no newly trained checkpoint. Set `PYTHONPATH` to this package's `runtime` before loading `planner.VEHybridPlanner` via the nuPlan launcher. Constructor: `horizon_seconds=8.0`, `sampling_time=0.1`. Adapt the evaluated launcher manifests to your local DB paths and nuPlan config installation. Keep seed 3407, benchmark mode, scenario IDs and backend constants unchanged for comparison.

Both benchmark launchers used two GPUs, one process per GPU, with eight optimizer workers per process. Full future GT is never passed to online inference. Raw datasets, feature caches, compiled dependencies, sensor assets and simulation dumps are not published.

## Final matched scores (0–100)

| Benchmark | N | VE-hybrid | PDM-Closed | RTV-G |
|---|---:|---:|---:|---:|
| Test14-hard reactive | 272 | 84.2653 | 75.1878 | 68.5377 |
| InterPlan | 80 | 46.9166 | 41.6761 | 62.6851 |

InterPlan VE-hybrid: collision metric 96.25, TTC 93.75, progress 60.4988, drivable-area compliance 81.25. Thus improved progress/TTC does not imply improved drivable-area safety. The comparison JSON additionally contains a 77-scenario intersection with Flow Planner; do not mistake its scores for the full 80-scenario results. All metrics are local evaluations, not official leaderboard submissions.

## Licensing and limitations

Preserve `source/LICENSE` and upstream copyright headers. External libraries retain their own licenses and are retrieved separately. The reused NDPNet, M2I and nuPlan assets retain their original terms. Stale upstream class docstrings mentioning QCNet do not describe VE-hybrid inference: `ve_predictor.py` replaces it with E-NDPNet. No claim of official Vec-QMDP reproduction, paper-equivalent runtime or independent safety guarantee is made.
