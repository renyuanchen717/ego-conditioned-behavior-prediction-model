# Frozen V4 planner and evaluation

V4 uses the E-NDPNet conditional predictor and the clearance-progress planner. The learned ERD-6 parameters are the [bundled conditional checkpoint](../../checkpoints/erd6/conditional_best.pt). V4's planner behavior is defined by the [frozen configuration](freeze/config.json) and [evaluated planner source](../../research/research_planner.py). External NDPNet and M2I weights, their download sources, and their SHA-256 digests are listed in the [weight manifest](../../setup/weights.json).

| Reactive benchmark, seed 0 | Completed | Validated score out of 100 |
| --- | ---: | ---: |
| [Test14-hard](test14/aggregation_validation.json) | 272/272 | 76.579393 |
| [InterPlan80](interplan80/aggregation_validation.json) | 80/80 | 63.411479 |

Both decision audits passed. The [selection record](freeze/selection.json) documents access to target results during development. Interpret the scores as benchmark performance of a target-informed configuration.

Each benchmark directory contains the run protocol, per-scenario summary, coverage, aggregation validation, selection audit, launcher provenance, and one compressed evidence archive per scenario. Archives contain official metric parquets, the runner report, candidate scores and decisions, wall times, effective configuration, command, and completion marker. Raw datasets, maps, simulation histories, and first-frame replay tensors remain local under the repository's [distribution conventions](../../THIRD_PARTY_NOTICES.md).

## Reproduce

Follow the [setup instructions](../../docs/SETUP.md) and use the [recorded external revisions](../../setup/installation.json). The strict launcher checks external source and binary hashes against the frozen environment. Run from the repository root with the nuPlan databases and maps available and the documented environment variables set.

```bash
for benchmark in test14hard_reactive interplan80; do
  python research/launch.py --config results/v4/freeze/config.json \
    --code-source research --manifest "configs/${benchmark}_manifest.json" \
    --benchmark "$benchmark" --seed 0 --allocator 'expandable_segments:True,garbage_collection_threshold:0.2' \
    --output "outputs/v4_reproduction/$benchmark"
done
```

## Audit the published results

To verify the released outputs without rerunning simulation, use the evaluation environment and extract the evidence into a fresh directory. For example, run the following from the repository root.

```bash
for arm in test14 interplan80; do
  audit_dir="outputs/v4_evidence/$arm"
  mkdir -p "$audit_dir"
  cp "results/v4/$arm/protocol.json" "results/v4/$arm/config.json" "$audit_dir/"
  for archive in "results/v4/$arm/evidence/"*.tar.gz; do
    tar -xzf "$archive" -C "$audit_dir"
  done
  python research/validate_aggregation.py "$audit_dir"
  python research/audit_decisions.py "$audit_dir"
done
```
