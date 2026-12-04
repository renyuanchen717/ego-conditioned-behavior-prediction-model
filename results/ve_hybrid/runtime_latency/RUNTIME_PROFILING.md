# Full-callback measurements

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

See latency.csv for initialization-inclusive and warmed windows, maximum and percentile latencies. Callback samples include module host durations. For concurrent runs the conditional timing field measures work still visible after scoring and relation preparation, and cannot measure total GPU inference independently. Process CPU and memory fields refer to the parent process. Sequential workloads used GPU 0. Separate correctness diagnostics on GPU 1 used one CPU thread.

## Neural stage diagnostics

The audit places synchronization at both boundaries of each named method. Values include preprocessing and output materialization inside that method. The production callback measurements use the original synchronization. These method durations overlap during planning. Each scenario uses up to 17 measurements after the first 5 calls. Detailed counts and percentiles are in neural_stage_diagnostic.csv.

- audit-batch-sub100 erd6_predict mean across scenario means 11.19 ms
- audit-batch-sub100 m2i_prepare mean across scenario means 48.45 ms
- audit-batch-sub100 ndp_extract mean across scenario means 57.68 ms
- audit-final-stable erd6_predict mean across scenario means 11.39 ms
- audit-final-stable m2i_prepare mean across scenario means 36.22 ms
- audit-final-stable ndp_extract mean across scenario means 60.11 ms
- audit-graphs-sub100 erd6_predict mean across scenario means 18.47 ms
- audit-graphs-sub100 m2i_prepare mean across scenario means 45.77 ms
- audit-graphs-sub100 ndp_extract mean across scenario means 131.62 ms
- audit-parallel-sub100 erd6_predict mean across scenario means 16.97 ms
- audit-parallel-sub100 m2i_prepare mean across scenario means 40.70 ms
- audit-parallel-sub100 ndp_extract mean across scenario means 51.55 ms
