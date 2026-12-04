# Optimized VE-hybrid runtime release

The selected planner is **stable** at commit `70d39e58252d3ca01f04dc0f65c2dc35e447310d`. Its independent full-callback means were **128.93, 128.40 ms** on three InterPlan scenarios. The last run was **1.48x faster** than the 189.89 ms reference configuration, with a three-scenario score of **58.20** compared with **56.89**. Each run includes 300 consecutive callbacks per scenario, including first-step work.

| Run | Callbacks | Mean ms | Median ms | P95 ms | P99 ms | Under 100 ms (%) | Score / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 900 | 189.89 | 194.40 | 339.09 | 507.72 | 19.44 | 56.890 |
| stable | 900 | 128.93 | 139.93 | 170.52 | 417.93 | 30.22 | 58.197 |
| stable_confirmation | 900 | 128.40 | 136.86 | 168.01 | 409.71 | 30.33 | 58.197 |
| adaptive | 900 | 97.29 | 108.98 | 126.04 | 350.11 | 34.67 | 47.410 |

| Scenario | Mean ms | P95 ms | Driving score | Collision | Drivable | TTC | Comfort | Direction | Lane changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Low traffic | 73.15 | 108.79 | 99.56 | 100 | 100 | 100 | 100 | 100 | 100 |
| Overtaking | 153.06 | 159.59 | 0.00 | 100 | 100 | 100 | 100 | 50 | 100 |
| Dense traffic | 159.00 | 177.78 | 75.03 | 100 | 100 | 100 | 100 | 100 | 60 |

All safety columns are official metric scores on a 0-100 scale. The overtaking scenario also scored zero in the reference configuration. The fastest single-GPU experiment, **adaptive**, averaged 97.29 ms with a subset score of 47.41. The reference 73.7193 InterPlan score and the published Test14-hard scores belong to the frozen planners. Coverage for this runtime release is three scenarios. The deadline fraction and tail latency above describe its suitability for a 10 Hz control loop.

## Model and execution

The release overlaps current-frame NDPNet feature extraction, M2I relation prediction, native Vec-QMDP planning, and outer proposal generation. NDPNet runs in a separate process on the same GPU. Static road features are cached and assembled in batches. The existing native tracker and rollout libraries remain in use. The production settings use up to two representative conditional plans when reactors are present, six relation targets, an 80 m neural map query, 0.4 and 1.0 route speed fractions, and a six-tick IDM leader refresh. CUDA matrix multiplications allow TF32. Final geometry and safety checks still run. The Triton attention kernel, CUDA Graphs, dual-GPU placement, and custom C++ TTC broad phase were evaluated separately and are optional experiments in this source tree.

NDPNet, M2I and ERD-6 use the same trained architectures and checkpoint bytes throughout this study. The deployment changes the planner surrounding these models. Experiments vary the candidate set, conditional plan and relation budgets, current-frame scene extent, numeric precision, and scheduling. The selected launcher in `research/runtime_latency/stable_planning.sh` and its child scripts specify its exact settings. The version table records each comparison commit. [Checkpoint hashes](weights.sha256) and [experiment versions](versions.csv).

~~~mermaid
flowchart LR
 A[Simulator observation and history] --> B[Python scene and route adapter]
 B --> N[Frozen NDPNet on GPU]
 B --> R[M2I relations]
 N --> C[C++ Vec-QMDP belief tree and trajectory optimizer]
 B --> P[Route, stop and detour candidates]
 P --> T[Native tracking and rollout]
 C --> T
 T --> S[Constant-velocity geometry and safety scores]
 T --> E[Conditional ERD-6 on GPU]
 R --> E
 N --> E
 S --> F[Outer scoring and final safety checks]
 E --> F
 F --> O[Simulator ego trajectory]
~~~

## Inference measurements

| Synchronized method | Measurements | Mean ms |
| --- | --- | --- |
| erd6_predict | 51 | 11.39 |
| m2i_prepare | 51 | 36.22 |
| ndp_extract | 51 | 60.11 |

These separate diagnostics bracket real model methods with CUDA synchronization. NDP extraction includes feature preparation and materialization inside the worker. M2I preparation includes relation features. ERD-6 prediction includes native-mode fallback when no actor reacts. The methods can overlap with CPU planning. The full-callback table measures elapsed time from entry into nuPlan's planner callback through return of the trajectory using production synchronization. Simulator time outside the callback, planner construction, map initialization before the callback and checkpoint loading are outside that boundary. Per-step map and initialization work inside the callback is included. [Stage diagnostics](neural_stage_diagnostic.csv) and [all callback distributions](latency.csv).

## Reproduce on AutoDL

The run uses the existing nuPlan/InterPlan data and map store, Vec-QMDP backend, frozen checkpoints, and Python environment. The archived environment file lists the tested filesystem layout. The three archived Hydra command manifests select the exact database logs, modified scenario tokens, reactive agents, seed 3407, and official metric configuration. The diagnostic launcher replaces each recorded executable and output directory. See the [frozen planner setup](../../../research/interplan_ve/README.md), [dependency versions](inputs/environment.json) and [scenario manifests](inputs).

With the source checkout directly under `/root/autodl-tmp/ve-research`, run these commands from its root. Existing workspace installations already have the manifests and environment file. To populate a new workspace, copy `inputs/env.sh` to `../baseline/env.sh` and the three token directories under `inputs/` to `../baseline/interplan80/runs/`. Provision the dependencies and assets in the paths defined by that environment first.

~~~bash
source ../baseline/env.sh
bash research/runtime_latency/build.sh
bash research/runtime_latency/build_idm.sh
PREFIX_STEPS=0 bash research/runtime_latency/stable_planning.sh runtime-release-$(date +%s)
~~~

The default one-planner launch uses GPU 0. The dual-device experiment additionally uses GPU 1 for the scene backbone. `PREFIX_STEPS=0` runs each scenario to completion. Outputs are written beneath `../runtime-output/` with the supplied label. `end_to_end.jsonl` records elapsed wall time, `steps.jsonl` records stage timings, and `aggregator_metric/*.parquet` contains the official scenario result. The initialization-inclusive and warmed results are both present in the latency CSV. The child process has independent memory accounting, so parent-only memory fields undercount total deployment memory.

## Evidence and experiment source

- [Full runtime report](RUNTIME_FINAL_REPORT.md), [profiling](RUNTIME_PROFILING.md), and [numerical parity](NUMERICAL_PARITY_REPORT.md)
- [All official scenario metrics](official_metrics.csv) and [per-callback measurements](callback_samples.csv.gz)
- [C++ migration record](CPP_MIGRATION_LOG.md) and [test protocol](RUNTIME_RESEARCH_PLAN.md)
- [Git bundle for ablation commits](runtime-branches.bundle). The bundle requires frozen commit `e037fad8d0b79d6bc875db194c53ab4bea9e4dc2` in the local Git history. From the repository root, import the experiment refs with the following command.

~~~bash
git fetch results/ve_hybrid/runtime_latency/runtime-branches.bundle 'refs/heads/*:refs/remotes/runtime-study/*'
~~~

To reproduce the fastest single-GPU experiment using the same archived workspace, run these commands after importing the bundle. It is an experimental comparison.

~~~bash
git worktree add --detach ../runtime-speed-comparison refs/remotes/runtime-study/runtime-adaptive-routes
cd ../runtime-speed-comparison
PREFIX_STEPS=0 bash research/runtime_latency/adaptive_planning.sh speed-comparison-$(date +%s)
~~~

The direct-array version used a single GPU and recorded 97.61 ms with a score of 53.92. Its commit and launcher are in versions.csv.

To check a new run, execute `python results/ve_hybrid/runtime_latency/summarize.py /path/to/runtime-output/run-label` from the source checkout. The script verifies the three scenario identities and counts before computing the pooled latency percentiles and mean official score. The selected confirmation run also includes the resolved Hydra configuration in each archived scenario directory.
