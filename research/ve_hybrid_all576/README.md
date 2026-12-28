# Optimized VE-Hybrid All-576

This directory accompanies the [A2_all and A6 release](../gate_study/RELEASE.md). Apply the included planner patch in an isolated checkout before building. Historical commit IDs refer to the original research workspace.

## What changes

The published accelerated source is `0079dfd03dcf0e1dc19cda19ba8e20fd43c475e4`. The published score reference is multi-clearance commit `e037fad8d0b79d6bc875db194c53ab4bea9e4dc2`. Between those versions the planner gained threaded tracking, native Gram and lateral kernels, cached route geometry and reuse of scoring data. See [runtime tests](../../RUNTIME_EXACT_DECISION.md). The All-576 branch also installs the local ERD-6 epoch 30 and independently selected vehicle–pedestrian and vehicle–cyclist classifiers. VV retains the official model. The original planner is separately preserved under VE_local.

At the end of Step1_Generate, each C++ worker writes its slab in a per-process frame. Slot k reads SIMD lane div_mod(k,8), with 9 lateral groups and 8 lanes per group. The flat index is 72 times the worker number plus k. All five published fields are copied at 81 timestamps before Step2_Evaluate. A generation check rejects missing or repeated workers. The internal optimizer and reward are retained for state continuity, winner identification and reward ranks. The normal branch checks all five fields against the winner before emergency or short-path overrides. A native static-motion call has no generated slots and uses its static output once.

One simulator runs in each process. The vector export is copied to independent NumPy buffers. The planner subtracts the heading-aligned rear-axle-to-center vector and adds the fixed first-frame center origin. The zero-time reference can be laterally offset. PDM starts tracking at the measured ego pose. Rule candidates keep their order and flags. Vec slots follow them in worker order. The tracked center at 0.1 through 8.0 seconds, expressed relative to the current scene origin, conditions ERD-6. The controller receives the chosen raw reference. The separate original C++ tracker belongs only to the retained internal diagnostic selection.

Exact reference bytes including velocity and acceleration key a per-step cache. Every rule row is retained, as is the original short final inference batch. Even if two distinct references map to the same center trajectory, they remain separate cache keys. The planner verifies plan equality before indexing cached responses. It restores metric arrays to all slots before the final global progress and goal normalization and preserves stable tie order. No reward or CV filtering is used to decide eligibility. GPU OOM during the forecast loop halves the chunk size and reruns the batch. A process that cannot finish runs again from the beginning of the scenario. The new occupancy implementation queries the original map for untouched objects, and uses a conservative bounding radius followed by exact Shapely polygon intersection on each candidate's forecast boxes. The branch preserves the existing four-second score, 0.9-second extra TTC look-ahead, CV veto, detour direction indices, approach credit, road and obstacle checks.

## Vista build

The tested workspace contains sibling directories All576, ECP, WOMD_interaction, nuplan, VE_eval and VE_local. A576work stores the build, caches and runs outside Git. Use a fresh workspace for independent reproduction. The original setup requires licensed nuPlan logs and maps, the local checkpoints and ECP's installed Python environment. The [environment](../../results/ve_hybrid_all576/environment.txt) records the installed versions. ECP/setup/activate.sh supplies the official NDPNet and M2I paths, nuPlan-devkit e9241677997dd86bfc0bcd44817ab04fe631405b and interPlan a85024a48935c92ec0d7c2a8cc2e583d01514469. External VecQMDP Reactive 1bad54337e05f6e39c0227f7257b430d62ca3b38 supplies dependencies with the existing ARM SIMDe adaptation in ECP/planners/vecqmdp/reactive.patch. The C++ planner sources themselves belong to this branch. ECP also provides Boost.Python 47d5bc76f69e20625214381c930a2fad5765e2b3 and SIMDe 71fd833d9666141edcd1d3c109a80e228303d8d7. Build on a GH200 compute node with working CUDA access.

```bash
# From the common parent on Vista, using a clean All576 checkout
mkdir -p A576work
cd All576
git apply research/gate_study/all576.patch
ln -s "$(realpath ../ECP/external/VecQMDP/external)" planners/ve_hybrid/source/external
cd research/ve_hybrid_all576
bash build.sh >../../../A576work/build.log 2>&1
source env.sh
```

The local weights are WOMD_interaction/run_30epochs/best.pt and m2i_relation/{pair_vp,pair_vc}/best.pt. The hash manifest uses WOMD_interaction/test_m2i_vp_vc/metrics.json. Exact disabled replay requires the previously recorded VE_eval/results/{interplan80/168c4e592f1b5984-s2,test14hard_reactive/003445cf99235331} first_step.npz and steps.jsonl. The release contains the learned prediction heads. Obtain external weights, simulator assets and data separately.

## Checks and simulation

```bash
bash tests/panel.sh
python tests/verify.py
python tests/check_panel.py
screen -dmS all576_primary bash -c 'WORKERS=5 bash full.sh >../../../A576work/full.log 2>&1'
python status.py
```

For resumption, use the same command with a fresh log once the previous scheduler has exited. The scheduler validates the protocol, skips existing signed records, archives interrupted attempts and retries with fewer workers. full.sh checks the source revision under the implementation directories. Run at the freeze commit. To run the two suites strictly in order including all retries, use `python ../../results/ve_hybrid_all576/ordered.py` from this directory after validation, copying the analysis script from the report revision first. The initial run used a single queue and a one-time priority retry for InterPlan. The historical priority script requires a paused scheduler PID and is unnecessary on a fresh run.

Use `configs/disabled.json` for the local single-winner control. Use `bash profile.sh` on an idle GPU for the matched 12-step prefixes. Environment overrides for tests are confined to test.sh. The primary run must have no prefix, audit, intervention, replay or token filters. The benchmark seed is 3407. Vec-QMDP retains its own internal seed 42.

## Reporting

Use the analysis scripts from the report revision after evaluation. Run them from results/ve_hybrid_all576 with the same Python environment. The released checkpoint comparison on InterPlan requires a separate clean accelerated source export and the already built unmodified ARM backend in VE_local. The optional reference/run.sh prepares that export. The matched local control uses VE_eval/results with exactly the same model weights as All-576.

```bash
python analyze.py
python selection.py
python audit.py
python runtime_summary.py
python write_report.py
```

The summary score is the mean of one official scenario row per manifest token, multiplied by 100. A valid zero is retained. Incomplete coverage is explicitly flagged. Counts of selected candidates use all completed planning steps, including static steps in the denominator. A distinct slot is not evidence of distinct geometry. Geometry uniqueness here compares all 81 raw SE2 states exactly after canonicalizing signed zero.
