# Selected planner

Best quality-eligible repeated version **stable**, commit 70d39e58252d3ca01f04dc0f65c2dc35e447310d. Full-callback means 128.93 ms, 128.40 ms. Previous confirmed mean 189.89 ms. Speedup using the last independent run 1.48x by mean, 2.02x by P95, and 1.24x by P99.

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
