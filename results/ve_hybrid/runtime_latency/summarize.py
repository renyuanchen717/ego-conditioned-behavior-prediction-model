"""Summarize a complete three-scenario VE-hybrid runtime run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = ('7bc92573f75d5a4c-dlgrom', '2d62c3139aa95007-s12', 'd480a5d2b0fe5fe6-dhgloa')

def describe(label, ms, score):
    median, p95, p99 = np.percentile(ms, [50, 95, 99])
    return dict(scenario=label, steps=len(ms), mean_ms=np.mean(ms), median_ms=median,
                p95_ms=p95, p99_ms=p99, under_100_pct=100*np.mean(ms < 100), score=score)

def summarize(directory):
    rows = []
    callbacks = []
    scores = []
    for token in SCENARIOS:
        case = directory / token
        records = [json.loads(line) for line in (case/'end_to_end.jsonl').read_text().splitlines()]
        if [row['step'] for row in records] != list(range(300)):
            raise ValueError(f'{token} requires 300 consecutive callbacks')
        durations = 1000*np.array([row['seconds'] for row in records])
        metric_files = list((case/'aggregator_metric').glob('*.parquet'))
        if len(metric_files) != 1:
            raise ValueError(f'{token} requires one official metric aggregation')
        metrics = pd.read_parquet(metric_files[0])
        score = 100*float(metrics.loc[metrics.scenario == token, 'score'].item())
        scores.append(score)
        callbacks.append(durations)
        rows.append(describe(token, durations, score))
    rows.append(describe('all', np.concatenate(callbacks), np.mean(scores)))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(summarize(parser.parse_args().run).round(3).to_string(index=False))
