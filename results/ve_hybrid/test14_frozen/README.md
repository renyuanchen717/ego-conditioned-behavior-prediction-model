# Frozen VE-hybrid on Test14-hard reactive

The primary multi-clearance tree scored **83.7344** and the static-blocker comparison scored **83.6785**. Each completed the same 272 scenarios across 14 types. Both exceeded 80 and scored slightly below the original VE-hybrid's 84.2653. Their gains on the InterPlan development benchmark did not carry over as gains over the original planner on Test14-hard.

| Planner | InterPlan 80 development | Test14-hard reactive |
|---|---:|---:|
| PDM-Closed | 41.6761 | 75.1878 |
| RTV-G | 62.6851 | 68.5377 |
| Frozen V4 | 63.41 | 76.58 |
| Original VE-hybrid | 46.9166 | 84.2653 |
| Multi-clearance tree | 73.7193 | 83.7344 |
| Static-blocker tree | 74.7585 | 83.6785 |

## Protocol and coverage

Both variants were selected before examining their Test14-hard results. Planner code, reward settings, inference configuration and pretrained weights stayed frozen. The evaluation used `closed_loop_reactive_agents`, the `test14-hard` filter, `nuplan_challenge` metrics and seed 3407. The reported scores use the historical Test14-hard aggregation on a 0–100 scale. These are repository evaluation results. The first four table rows are historical references. Original VE-hybrid used seed 3407 and Frozen V4 used seed 0. [Comparison records](comparison-table.csv)

| Frozen planner | Evaluated source commit | Scenario metrics | Breakdown by type |
|---|---|---|---|
| Multi-clearance tree | `e037fad8d0b79d6bc875db194c53ab4bea9e4dc2` | [272 rows](multi-per-scenario.csv) | [14 types](multi-by-type.csv) |
| Static-blocker tree | `1291e804bfb3e21277e91799ca8436947b16653e` | [272 rows](static-per-scenario.csv) | [14 types](static-by-type.csv) |

## Metrics and failure analysis

| Metric (0–100) | Multi-clearance | Static-blocker |
|---|---:|---:|
| Drivable area compliance | 98.90 | 98.90 |
| Driving direction compliance | 98.35 | 98.35 |
| Comfort | 86.76 | 87.13 |
| Making progress | 96.32 | 96.32 |
| Progress along expert route | 82.17 | 82.30 |
| No at-fault collisions | 98.16 | 97.98 |
| Speed limit compliance | 99.09 | 99.01 |
| Time to collision within bound | 88.60 | 88.60 |

The planners scored within 0.01 points of each other in 234 scenarios. Each scored zero in 17, including 16 shared zeros. For each planner, insufficient progress accounted for 10 zero scores, at-fault collisions for four, drivable area for three and driving direction for two. These counts overlap. The lowest-scoring type for both was `high_lateral_acceleration`. The aggregate difference of 0.056 points masks two large reversals. On `33187fb09d0e52f8`, multi-clearance scored 91.95 and static-blocker scored zero. On `5d392fa38ff65c3f`, static-blocker scored 96.24 and multi-clearance scored zero. [Paired scenario scores](paired-planners.csv) · [Failure analysis](failure-analysis.json)

## Runtime and evidence

Both planners ran concurrently on two NVIDIA A800 GPUs. The evaluation took 6 h 19 min 44 s from first start to last completion, including recovery from 11 out-of-memory retries. The final results contain one score per scenario per planner. Latency measures end-to-end planning calls under this workload.

| Planner | Planning calls | Mean (s) | Median (s) | P95 (s) | Maximum (s) |
|---|---:|---:|---:|---:|---:|
| Multi-clearance | 40,562 | 1.249 | 0.987 | 3.090 | 22.925 |
| Static-blocker | 40,562 | 1.205 | 0.953 | 2.996 | 22.852 |

The machine-readable summary includes full-precision scores, metric coverage, latency and timing. The retained evidence archive has SHA256 `9b9d60eb6ec0235f4f1674a4f5a44469ba5ba24156d57eccdebd9f9a4b3f4db2`. [Evaluation summary](final.json)
