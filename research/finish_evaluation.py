"""Wait for complete throughput runs, then profile and report frozen planners.

Run in the activated environment on the allocated GPU node. Does not retry failed
simulations or call an incomplete run complete; failures require explicit repair.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/research'


def run(script, *args):
    command = [sys.executable, str(ROOT / 'research' / script), *map(str, args)]
    print('RUN', command, flush=True)
    subprocess.run(command, check=True)


expected = {'final_v3_test14': 272, 'final_v3_interplan80': 80,
            'dev13_ttc3_cv': 13, 'interdev17_ttc3_cv': 17}
while True:
    counts = {}
    for name, count in expected.items():
        root = OUT / name
        errors = list(root.glob('*/error.json'))
        assert not errors, errors
        counts[name] = len(list(root.glob('*/complete.json')))
        assert counts[name] <= count
    print(time.strftime('%Y-%m-%d %H:%M:%S'), counts, flush=True)
    if counts == expected:
        break
    time.sleep(30)

# Completion markers precede process exit by a few moments. The profile itself
# verifies GPU and simulation-worker isolation throughout every measurement.
time.sleep(20)
for version in ('v3', 'v1'):
    freeze = OUT / f'final_{version}_freeze'
    latency = OUT / f'final_{version}_latency'
    run('profile_isolated.py', '--freeze', freeze, '--output', latency)
    report = OUT / f'final_{version}_report'
    run('final_report.py', '--freeze', freeze,
        '--test14', OUT / f'final_{version}_test14',
        '--interplan', OUT / f'final_{version}_interplan80',
        '--reference-test14', OUT / 'reference_test14_seed0',
        '--reference-interplan', OUT / 'reference_interplan80_seed0',
        '--latency', latency, '--output', report)
    run('plot_results.py', report)
    run('breakdowns.py', OUT / f'final_{version}_test14')
    run('breakdowns.py', OUT / f'final_{version}_interplan80')

run('paired_analysis.py', OUT / 'dev13_ttc3_cv',
    OUT / 'dev13_balanced4_near2_ttc3', '--output',
    ROOT / 'research/reports/ttc3_ordinary_prediction_ablation.json')
run('paired_analysis.py', OUT / 'interdev17_ttc3_cv',
    OUT / 'interdev17_balanced4_near2_ttc3', '--output',
    ROOT / 'research/reports/ttc3_synthetic_prediction_ablation.json')
run('profile_isolated.py', '--freeze', OUT/'final_v3_freeze', '--output', OUT/'final_v3_blockage_latency', '--manifest', ROOT/'research/manifests/crosswise_development3.json', '--benchmark', 'interplan_dev')
run('summarize.py', OUT/'final_v3_blockage_latency')
run('profile_isolated.py', '--freeze', OUT / 'final_uncached_profile_freeze',
    '--output', OUT / 'final_uncached_profile_latency')
run('summarize.py', OUT / 'final_uncached_profile_latency')
print('COMPLETE: both frozen full-benchmark reports and isolated profiles', flush=True)
