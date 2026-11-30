# Reproducibility boundaries

The numerical tables were recomputed from saved per-scenario aggregator files. All 13 historical complete E-NDPNet InterPlan variants used the same 80 identities; only RTV/RTV-G and relevant baselines are packaged here. `results/per_scenario_metrics.json` contains the selected raw numeric records. Test14-hard has 272 exact tokens. This is not the entire official challenge's hidden test set.

The packaged RTV/RTV-G algorithms are copied from their evaluated source; packaging changes import paths, configurable checkpoint/data locations and launch entry points. `provenance/copied_sources.json` records source SHA256 values. Weights are tensor-identical to the original checkpoints. `results/release_model_audit.json` records real-cache prediction parity and exact native bypass checks. Import audits cover all three packaged planner variants.

A fresh full closed-loop evaluation has not been rerun after packaging. A new dependency installation, runner/configuration differences and CPU/GPU scheduling can change execution or timing. Do not describe import/model parity tests as full benchmark replication. All original local simulation results were preserved, and the stopped evaluation was not resumed.

RTV and RTV-G are not standalone trained planners: their learned dependencies are frozen NDPNet, the frozen M2I relation network and ERD-6. Candidate/scorer differences have no separate neural checkpoint.

The centerline4 experimental lineage is included for transparency. It completed only 24/272 scenarios, had four runtime failures because no fully rule-compliant emergency trajectory was available, and was stopped with two in-flight scenarios. Its completed-only score is not comparable with a full 272-scenario average. Two earlier regression samples are included in those 24 and must not be counted twice.
