# Full planning step latency on three scenarios

Best quality-eligible repeated version **stable**, commit 70d39e58252d3ca01f04dc0f65c2dc35e447310d. Full-callback means 128.93 ms, 128.40 ms. Previous confirmed mean 189.89 ms. Speedup using the last independent run 1.48x by mean, 2.02x by P95, and 1.24x by P99.

| Version | Steps | Mean ms | Median ms | P95 ms | P99 ms | Under 100 ms (%) | Score / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 900 | 189.89 | 194.40 | 339.09 | 507.72 | 19.44 | 56.890 |
| compact | 900 | 156.53 | 166.24 | 220.16 | 476.91 | 19.00 | 56.870 |
| process | 900 | 140.21 | 143.17 | 190.22 | 437.81 | 25.67 | 56.870 |
| batch | 900 | 132.39 | 139.53 | 174.33 | 409.26 | 28.78 | 58.197 |
| route | 900 | 112.40 | 122.83 | 141.18 | 396.65 | 29.00 | 53.899 |
| stable | 900 | 128.93 | 139.93 | 170.52 | 417.93 | 30.22 | 58.197 |
| adaptive | 900 | 97.29 | 108.98 | 126.04 | 350.11 | 34.67 | 47.410 |
| graphs | 900 | 110.78 | 100.22 | 130.82 | 579.98 | 48.78 | 53.017 |
| dual | 900 | 96.34 | 105.39 | 124.37 | 362.59 | 33.89 | 53.044 |
| parallel | 900 | 98.94 | 109.04 | 130.87 | 370.86 | 33.33 | 53.044 |
| native | 900 | 105.57 | 115.65 | 134.59 | 348.04 | 32.56 | 53.044 |
| packed | 900 | 104.02 | 112.20 | 137.88 | 369.25 | 33.11 | 53.047 |
| center | 900 | 101.72 | 109.35 | 129.63 | 360.77 | 33.00 | 53.047 |
| async | 900 | 117.90 | 127.45 | 154.55 | 392.51 | 24.00 | 53.899 |
| fused | 900 | 111.21 | 117.43 | 147.37 | 411.78 | 30.11 | 53.901 |
| geometry | 900 | 108.04 | 113.31 | 153.66 | 377.50 | 32.22 | 53.901 |
| array | 900 | 97.61 | 106.32 | 128.87 | 355.16 | 39.22 | 53.919 |
| confirmation | 900 | 132.86 | 140.65 | 176.97 | 424.46 | 29.67 | 58.197 |
| stable_confirmation | 900 | 128.40 | 136.86 | 168.01 | 409.71 | 30.33 | 58.197 |
| speed_confirmation | 900 | 98.18 | 108.91 | 129.39 | 363.27 | 34.22 | 47.410 |
| repeat | 900 | 133.18 | 140.36 | 175.58 | 423.27 | 27.89 | 58.197 |

| Scenario | Mean ms | P95 ms | P99 ms | Under 100 ms (%) |
| --- | --- | --- | --- | --- |
| 2d62c3139aa95007-s12 | 153.06 | 159.59 | 406.54 | 0.00 |
| 7bc92573f75d5a4c-dlgrom | 73.15 | 108.79 | 335.83 | 91.00 |
| d480a5d2b0fe5fe6-dhgloa | 159.00 | 177.78 | 434.08 | 0.00 |

| Scenario | Score | no_ego_at_fault_collisions | drivable_area_compliance | time_to_collision_within_bound | ego_is_comfortable | driving_direction_compliance |
| --- | --- | --- | --- | --- | --- | --- |
| 7bc92573f75d5a4c-dlgrom | 99.561 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2d62c3139aa95007-s12 | 0.000 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 |
| d480a5d2b0fe5fe6-dhgloa | 75.029 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

| Host stage | Mean ms |
| --- | --- |
| generation_ms | 72.37 |
| cv_scoring_ms | 20.99 |
| conditional_inference_ms | 14.70 |
| scoring_ms | 8.43 |
| return_preparation_ms | 3.80 |
| relation_ms | 0.03 |
| backbone_ms | 0.02 |

Layer test covers 30 frozen layers, with maximum absolute output difference below 1e-6 in FP32. The real-graph check compares the original and fused backbone with TF32 on 8 shared, nonempty observations. Maximum mode-trajectory displacement for fused+TF32 versus eager FP32 was 0.0527 m. Top mode agreement was 83/83. Individual arms and per-frame values are in scene-parity.json. The C++ broad phase reproduced CV scores, conditional scores, safety decisions and score rankings on the three archived initial observations. Changing the input graph, candidate set, precision, or representative budgets can change the published trajectory. The three-scenario results do not establish the InterPlan 80 score or Test14-hard performance.

The measured pipeline uses frozen NDPNet, M2I and ERD-6 checkpoints. The surrounding planner policy and precision can differ. The evidence for a 100 ms deadline is the all-step fraction and tail distribution above. The Vec-QMDP paper separately reports 14 ms for planning and 65 ms including QCNet inference (Section VII-C, https://arxiv.org/pdf/2602.08334).

~~~mermaid
flowchart LR
 A[Python simulator and map adapter] --> B[GPU frozen NDPNet]
 B --> C[C++ Vec-QMDP tree and optimizer]
 A --> D[Route, stop and detour generation]
 D --> E[Native tracker and Python outer selection]
 C --> E
 B --> F[GPU M2I and ERD-6]
 E --> F
 F --> G[Conditional scoring and geometric safety checks]
 G --> H[Simulator trajectory]
~~~

## Speed and quality tradeoff

Fastest observed single-device version adaptive. Mean 97.29 ms, P95 126.04 ms, P99 350.11 ms. The fraction under 100 ms was 34.67%. Subset score 47.410 compared with 56.890.

The lane-change-to-goal measure in dense traffic fell from 40 to zero with the direct-route portfolio. The observed overtaking scenario scored zero in the reference. The subset mean weights each scenario equally.

The two-device variant averaged 96.34 ms. The same concurrent pipeline on one GPU averaged 98.94 ms.
