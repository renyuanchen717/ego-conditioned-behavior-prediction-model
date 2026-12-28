# V4, RTV and RTV-G with E-NDPNet

[**A2_all and A6** — prediction heads, checkpoints, multi-plan inference and All-576 benchmark results](research/gate_study/RELEASE.md)

## Optimized VE-hybrid

The optimized planner scored **73.7193** across all 80 official InterPlan development scenarios at seed 3407. [Planner, results and reproduction instructions](research/interplan_ve/README.md)

On all 272 Test14-hard reactive scenarios, the frozen multi-clearance tree scored **83.7344** and the static-blocker tree scored **83.6785** (seed 3407). [Evaluation report and per-scenario results](results/ve_hybrid/test14_frozen/README.md)

The accelerated multi-clearance planner uses four CPU workers for candidate tracking, C++ tracking kernels, and reuse of scoring intermediates. On three 12-step InterPlan prefixes, its mean full planning time fell from **849.4 ms to 649.7 ms**. All 36 fixed-input steps matched the frozen planner on candidate arrays, rankings, selection, collision and TTC times, and published trajectory digests. Independent runs also matched on rankings and published trajectories, with four differing score vectors. Full-benchmark scores above are for the frozen planners. [Implementation, timing and reproduction](RUNTIME_EXACT_DECISION.md)

## How V4 chooses a trajectory

V4 uses E-NDPNet to predict how nearby vehicles may respond to each candidate ego plan. When a stationary vehicle blocks the route, the planner can search for a detour. If the first search finds no path, V4 retries with a smaller clearance margin of 0.12 m. The resulting detour becomes a candidate alongside the planner’s other options. [Frozen V4 configuration](results/v4/freeze/config.json) · [Detour search](research/lattice_detour.py)

When all feasible candidates make little progress, V4 still gives more progress credit to a candidate that travels farther along the route. This lets the planner distinguish a short advance from a standstill while also scoring factors such as time to collision. [Trajectory scoring](research/robust_ttc.py)

The frozen planner completed all 352 reactive scenarios at seed 0. Target benchmark results informed configuration selection, including a 20-scenario InterPlan diagnostic covering crashed and parked vehicles. [Selection record](results/v4/freeze/selection.json)

To rerun V4, use the frozen configuration with `research/launch.py`. To audit the published scores, use the per-scenario evidence archives and validation commands. [V4 reproduction and audit guide](results/v4/README.md)

## Earlier RTV and RTV-G planners

Research implementation of paper-based RAD-style candidate expansion with ego-conditioned traffic prediction. **This is not the official RAD implementation.** RTV and RTV-G retain PDM-based scoring and do **not** include the RAD paper's explicit Euclidean goal-distance term.

This repository replaces the earlier D_m2i / Flow Planner release. Earlier versions remain in Git history. No Flow Planner weights or candidates are needed here.

## Components

- **E-NDPNet** = frozen pretrained NDPNet + official M2I vehicle–vehicle relation predictor + ERD-6 conditional reactor decoder. M2I uses observed history/map, not future GT. If ego is the influencer, its reactor uses ERD-6; otherwise the native NDPNet trajectories and probabilities are retained. Unknown/unsupported pairs fall back to NDPNet.
- **ERD-6** outputs six trajectories and six probabilities, conditioned on the full supplied 8s ego plan and frozen scene features. The best released conditional checkpoint is epoch 30, selected by validation reactor minADE@6 at 8s. A history-only best checkpoint is also supplied.
- **RTV** expands PDM candidates with topology-aware IDM proposals and a learned 128-entry trajectory vocabulary, then uses E-NDPNet Top-1 scoring and safety checks.
- **RTV-G** has the same prediction/candidate pipeline and corrected occupancy geometry. The InterPlan and Test14-hard planner core files were verified identical.
- `centerline4_experimental` is a separate, stopped experimental variant. Do not confuse it with the fully evaluated RTV-G. It adds centerline-constrained paths, full-8s checks and an engineering approximation to goal-directed scoring.

## Verified planning results

Scores and compliance metrics are percentages (0–100, higher is better). These are locally evaluated results, not copied paper scores.

| Planner | InterPlan 80 score | Test14-hard reactive score | Evaluation coverage |
|---|---:|---:|---|
| Frozen V4 + E-NDPNet | **63.41** | **76.58** | 80/80 and 272/272 |
| RTV + E-NDPNet, 8s scoring | 62.12 | Not evaluated | 80/80 InterPlan |
| RTV-G + E-NDPNet, 8s scoring | **62.69** | **68.54** | 80/80 and 272/272 |
| Official PDM-Closed comparator | 41.68 | 75.19 | Matched local scenario sets |

The 80-scenario InterPlan subset is **not** the 335-scenario protocol. Test14-hard is `closed_loop_reactive_agents` with IDM traffic. RTV-G does not outperform PDM-Closed on this full Test14-hard split.

| Planner / split | Collision compliance | TTC compliance | Progress | Mean logged planning step |
|---|---:|---:|---:|---:|
| RTV / InterPlan 80 | 96.25 | 71.25 | 56.45 | 2.832 s |
| RTV-G / InterPlan 80 | 98.75 | 72.50 | 56.24 | 2.842 s |
| RTV-G / Test14-hard reactive | 96.32 | 80.51 | 75.18 | 4.869 s |

Time includes prediction, proposal generation, checks and scoring; it is **not isolated neural inference latency**, not real-time performance, and is affected by CPU/GPU contention. Simulator replanning interval is 0.1s. See [full results](docs/RESULTS.md), per-scenario JSON and original source hashes in `results/` and `provenance/`.

## Weights

Project checkpoints are checked into `checkpoints/erd6/` and included in the release archive:

- `conditional_best.pt`: ERD-6, used by E-NDPNet in all reported RTV/RTV-G runs.
- `history_only_best.pt`: matched history-only ablation, not used by the planners.

Their tensors are unchanged; machine-specific checkpoint metadata was removed. File and original-checkpoint SHA256 values are in [the manifest](checkpoints/manifest.json). NDPNet and M2I remain external frozen dependencies with official download instructions and required hashes in [WEIGHTS.md](docs/WEIGHTS.md). No dataset/caches are distributed.

## Setup and usage

See [SETUP.md](docs/SETUP.md) for pinned dependencies and environment variables. Linux + CUDA is the supported evaluation environment.

```bash
pip install -e .
python scripts/verify_checkpoints.py --ndpnet "$NDPNET_CHECKPOINT" --m2i "$M2I_CHECKPOINT"
# Inspect commands first; no simulation is started by --dry-run.
python scripts/run_planning.py --planner rtvg --benchmark interplan80   --db-root "$NUPLAN_DB_ROOT" --output outputs/rtvg_interplan80 --gpus 0,1 --dry-run
# Remove --dry-run to evaluate. For Test14-hard use --benchmark test14hard_reactive.
```

Completed outputs are signature-checked before reuse. Use a separate output directory for each planner/benchmark. The launcher never reuses results with changed source/weight signatures.

Read [MODEL.md](docs/MODEL.md), [TRAINING.md](docs/TRAINING.md), and [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) before interpreting or reproducing results. Release verification used real cached inputs without publishing them; no benchmark was restarted for packaging.

## Attribution

Built on NDPNet, M2I, PDM-Closed / tuPlan Garage, nuPlan and InterPlan, with RAD-inspired candidates. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Project-authored code and checkpoints have no newly selected open-source license; public availability does not grant unrestricted reuse. Third-party components retain their own licenses.

## E-NDPNet training and validation data

See [the ERD-6 dataset documentation](datasets/erd6/README.md) for exact split manifests (59,307 training / 7,776 validation), role augmentation, reactor labels, audits and licensed native-data reconstruction. Raw WOMD data and feature caches are not publicly redistributed.


## VE-hybrid: Vec-QMDP + E-NDPNet

See [VE-hybrid implementation and reproduction notes](planners/ve_hybrid/README.md) and [completed evaluation results](results/ve_hybrid).
The release includes the modified Vec-QMDP core, candidate-conditioned E-NDPNet bridge, evaluated script snapshots, protocols and final matched metrics for 272 Test14-hard reactive and 80 InterPlan scenarios. Existing RTV/RTV-G/E-NDPNet files remain unchanged. Raw datasets and compiled binaries are excluded.
