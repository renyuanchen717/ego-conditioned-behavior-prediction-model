# Optimized VE-hybrid for InterPlan 80

VE-hybrid scored **73.7193** on the official InterPlan 80 development benchmark at seed `3407`. All 80 scenarios completed with zero failed attempts. The evaluated planner commit is `e037fad8d0b79d6bc875db194c53ab4bea9e4dc2`.

## How the planner works

At each planning step, VE-hybrid generates a native Vec-QMDP trajectory and tracked route candidates. When an observed obstruction blocks the route, it searches the HD map for compact and wide passing paths. The search penalizes abrupt steering changes. The planner checks how the controller would follow each proposed path and ranks candidates using frozen E-NDPNet predictions conditioned on the ego plan. The optimization reuses the NDPNet, M2I and ERD-6 checkpoints. [Planner implementation](portfolio.py) · [Evaluated configuration](multi_clearance.json) · [Checkpoint instructions](../../docs/WEIGHTS.md)

## Results

| Metric | Reproduced VE-hybrid | Optimized VE-hybrid |
|---|---:|---:|
| Official score | 46.9785 | 73.7193 |
| Zero-score scenarios | 38 | 13 |
| Drivable-area compliance (%) | 81.25 | 100.00 |
| At-fault collision compliance (%) | 96.25 | 98.75 |
| TTC compliance (%) | 93.75 | 93.75 |
| Route progress (%) | 60.50 | 66.54 |
| Driving-direction compliance (%) | 98.75 | 95.625 |
| Mean of per-scenario mean planning times (s) | 0.649 | 1.189 |

The planner recovered 25 baseline zeros and preserved every positive baseline score. The full evaluation took 96 minutes 50 seconds on two A800 GPUs with other experiments running concurrently. The 80 scenarios informed planner development. The frozen multi-clearance tree subsequently scored 83.7344 on all 272 Test14-hard reactive scenarios. [Cross-benchmark evaluation](../../results/ve_hybrid/test14_frozen/README.md) A same-seed diagnostic repeat showed variation in the official lane-change metric for one scenario.

## Reproduce in the prepared AutoDL workspace

The Linux evaluator reads the original seed-3407 simulator commands from the completed baseline. It expects the two-GPU research environment, the compiled Vec-QMDP backend, frozen checkpoints, the benchmark logs and maps, and the baseline records under `$VE_WORK/baseline/interplan80`. Those records include the protocol, verified summary, scenario manifest and per-case commands and completion markers. Each run needs more than 5 GiB free on its output filesystem. [Evaluator](evaluate.py) · [Base VE-hybrid setup](../../planners/ve_hybrid/README.md)

Start a detached session on AutoDL with `screen -S ve-interplan-repeat`, then run the following inside it. The command uses the evaluated checkout and creates a fresh output directory.

```bash
set -eu
cd /root/autodl-tmp/ve-research
source baseline/env.sh
export ECP_ROOT="$VE_WORK/multi-clearance-tree" RESEARCH_REPO="$VE_WORK/multi-clearance-tree"
test "$(git -C "$ECP_ROOT" rev-parse HEAD)" = e037fad8d0b79d6bc875db194c53ab4bea9e4dc2
scripts="$ECP_ROOT/research/interplan_ve"
out=$(mktemp -d "$VE_WORK/experiments/multiple-clearances-repeat.XXXXXXXX")
python "$scripts/evaluate.py" "$scripts/multi_clearance.json" "$out" --phase smoke
python "$scripts/evaluate.py" "$scripts/multi_clearance.json" "$out" --phase full
python baseline/summarize.py "$out"
python analysis/audit_frozen_protocol.py "$out" --require-full
```

Detach with Ctrl-A followed by D. The full phase reuses matching completed smoke cases. After aggregation, `verified_summary.json` contains the official score, `per_scenario.csv` contains individual results and `timing.csv` contains runtimes. The prepared workspace also holds the audited run under `experiments/multiple-clearances` and its evidence archive under `analysis/reproducibility/multiple-clearances-e037fad.tar.gz`.
