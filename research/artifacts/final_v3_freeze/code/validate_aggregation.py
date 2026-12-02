"""Reaggregate completed per-scenario official scores using upstream methods."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import InterplanWeightedAverageMetricAggregator

p = argparse.ArgumentParser()
p.add_argument('roots', nargs='+', type=Path)
a = p.parse_args()
repo = Path(__file__).resolve().parents[1]
for root in a.roots:
    protocol = json.loads((root / 'protocol.json').read_text())
    columns = {}
    for row in protocol['rows']:
        case = root / row['token']
        assert (case / 'complete.json').exists(), case
        frame = pd.read_parquet(next((case / 'aggregator_metric').glob('*.parquet')))
        result = frame[frame.log_name.notna()].iloc[0].to_dict()
        assert result.pop('scenario') == row['token']
        columns[row['token']] = {k: None if pd.isna(v) else v for k, v in result.items()}
    cls = WeightedAverageMetricAggregator
    if protocol['benchmark'].startswith('interplan'):
        cls = InterplanWeightedAverageMetricAggregator
    # These grouping methods only use scenario-type weights. Construct without
    # initialization to avoid side effects or changing any simulation settings.
    aggregator = object.__new__(cls)
    if cls is InterplanWeightedAverageMetricAggregator:
        path = repo / 'external/interPlan/interplan/planning/script/config/simulation/metric_aggregator/benchmark_weighted_average.yaml'
        config = yaml.safe_load(path.read_text())['closed_loop_reactive_agents_weighted_average']
        aggregator.scenario_type_weights = config['scenario_type_weights']
    grouped = aggregator._group_scenario_type_metric(columns)
    official = aggregator._group_final_score_metric(grouped)['final_score']['score'] * 100
    mean = np.mean([x['score'] for x in columns.values()]) * 100
    assert abs(official - mean) < 1e-10, (official, mean)
    report = dict(passed=True, count=len(columns), official_grouped_score=official,
                  scenario_mean_score=float(mean), aggregator_class=cls.__name__,
                  scope='Official grouping of official per-scenario scores; descriptive metric means use their recorded availability counts.')
    (root / 'aggregation_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(root.name, report, flush=True)
