# Planning evaluation results

All values below except runtime are percentages. Collision means no-ego-at-fault-collision compliance; progress is ego progress along the expert route. These are saved local evaluations.

| Run | Completed / expected | Score | Collision | TTC | Progress | Mean step (s) |
|---|---:|---:|---:|---:|---:|---:|
| interplan80_PDM_ENDPNetRADExpansion_r1/RTV | 80/80 | 62.12 | 96.25 | 71.25 | 56.45 | 2.832 |
| interplan80_PDM_ENDPNetRTV_G_r1/RTV | 80/80 | 62.69 | 98.75 | 72.50 | 56.24 | 2.842 |
| test14hard_CLR_PDMClosed_r1/PDM | 272/272 | 75.19 | 95.22 | 84.19 | 75.48 | Not measured |
| test14hard_CLR_RAD_centerline_rules_4s_full_r1/RTV | 24/272 | 70.01 | 91.67 | 66.67 | 72.39 | 16.595 |
| test14hard_CLR_RTV_G_r1/RTV | 272/272 | 68.54 | 96.32 | 80.51 | 75.18 | 4.869 |

InterPlan matched PDM-Closed baseline: score **41.6761**, collision **91.25**, TTC **90.00**, progress **44.9060** on the same 80 identities. Earlier numbers from different scenario selections must not be substituted.

RTV-G versus PDM-Closed on all 272 Test14-hard reactive scenarios: **68.5377 vs 75.1878**. RTV-G is 6.65 score points lower despite slightly higher collision compliance. Its TTC and progress are lower. RTV itself has no complete Test14-hard evaluation.

The centerline experimental run is incomplete and stopped; compare it only on matched completed identities. It is not the published 8s RTV-G result. No evaluations were restarted for this release.

See planning_summary.json for errors/timing and per_scenario_metrics.json for scenario-level numeric records. Timing is end-to-end logged planning-step time under concurrent jobs, not isolated GPU model latency.
