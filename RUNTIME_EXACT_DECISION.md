# Frozen-decision runtime experiment

The reference is the multi-clearance planner at e037fad8d0b79d6bc875db194c53ab4bea9e4dc2. The network architecture, weights, inference precision, candidate policies, search budgets and safety thresholds are inherited from that checkout. No model training or benchmark download was performed.

## Implementation

Four persistent CPU worker threads process contiguous candidate groups. Each group uses the original per-candidate SVD pseudoinverse and the original candidate order. The combined version includes the native design-Gram and lateral tracking kernels, static route geometry caching and reuse of traffic-independent scoring intermediates previously implemented in d5e7e70. Collision and TTC indices are initialized anew for conditioned scoring. Native libraries use C++17, -O3 and -ffp-contract=off. Setting VE_TRACK_THREADS=1 disables candidate threading. The Python simulator wrapper, CUDA predictors, underlying Vec-QMDP search and final trajectory publisher use the frozen planning interface.

## Experiment

AutoDL, GPU 0, one planner process, one BLAS thread and seed 3407. Each of three InterPlan scenarios contributed its first 12 replans. The first three steps per scenario were excluded from timing. All 36 were included in parity checks. The timer encloses AbstractPlanner.compute_trajectory. It includes conditional inference, final selection and output construction. Digest computation follows the timer. Independent production measurements use live native search and live neural outputs. Audit runs are excluded from timing. Timings are the observed distributions from a short panel.

| Implementation | Mean ms | Median ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| Frozen | 849.4 | 823.9 | 1166.0 | 1233.3 |
| Threaded frozen tracker | 765.8 | 757.5 | 1085.5 | 1151.4 |
| Threaded tracker plus native kernels and scoring reuse | 649.7 | 633.2 | 957.8 | 1017.9 |

| Scenario | Frozen mean ms | Combined mean ms |
|---|---:|---:|
| 2d62c3139aa95007-s12 | 847.0 | 653.9 |
| 7bc92573f75d5a4c-dlgrom | 665.3 | 457.3 |
| d480a5d2b0fe5fe6-dhgloa | 1036.0 | 837.9 |

Candidate generation averaged 347 ms frozen and 208 ms combined. Outer scoring averaged 167 and 118 ms. Relation inference averaged 84 and 82 ms, CV scoring averaged 66 and 65 ms. The conditional inference stage averaged 46.4 and 46.3 ms. Subtracting that stage from the full callback gives 803.1 and 603.5 ms. Other stage and bridging overheads remain included in those residuals.

## Equivalence

- Independent executions agreed on candidate counts, stable full and CV score rankings, selected indices, emergency braking, per-candidate collision and TTC times, and the published digest at every step. The extended ego-state digest also matched an independently executed frozen record run. Four independent frozen/combined steps had unequal score vectors. Two separate frozen executions differed in five score vectors. This establishes observed variability, without isolating every cause.
- Holding just the frozen native proposal fixed, the 36 frozen/combined score and CV score vectors agreed exactly. Each of the 72 threaded profile calls was compared to the original solver on identical poses. The forecast spread diagnostic still exhibited small numerical differences across runs, including frozen against frozen.
- For the strictest audit, save and replay the native proposal and the conditional predictor output. The live predictor is still called and the actor IDs and exact bytes of the conditioning plans must agree before substitution. Both planners execute their own candidate generation, rollout, map queries, scoring, safety checks and final selection. The checker compares candidate arrays, tracked 4 s and 8 s arrays, predictions entering scoring, actor IDs and both score arrays by dtype, shape and bytes. All decision log fields are compared apart from resource measurements and search durations. Equal score vectors imply equal stable rankings. Both historical and extended trajectory digests are checked on every callback. All 36 steps passed.
- The historical digest contains all published timestamps, rear-axle poses and velocity components. The extended digest adds rear-axle accelerations, angular velocity and acceleration, steering angle and rate, and auto-mode flag. State fields are packed as little-endian float64; the sampled timestamps are exactly representable.
- The panel supports conclusions about the tested scenario prefixes. Independent execution can produce different intermediate values. Full-benchmark score equivalence and a mean under 100 ms are unverified.

## Reproduce

In the existing AutoDL environment, place this checkout next to multi-clearance-tree under /root/autodl-tmp/ve-research. From the accelerated checkout run:

```bash
bash research/runtime_latency/reproduce_exact.sh exact-new-run
```

Use a fresh label for each run. The script builds the two libraries in a dedicated output directory, runs separate independent timing and paired audit arms, and executes the strict checker. Frozen weights, reactive simulation assets and seed are taken from the original manifests in baseline/interplan80/runs. Existing run evidence is under runtime-output/exact-step-frozen, exact-checked-production, exact-combined-fresh, exact-combined-paired and exact-strict-{record,replay}. The stopped Test14 evaluation was not used for this panel.


## Thread-count ablation

With the native kernels and scoring reuse enabled, a single tracking worker measured 688.7 ms mean, 678.8 ms median, 1010.7 ms P95 and 1055.2 ms P99. Four workers yielded a further 1.06x mean full-step speedup on this panel.
