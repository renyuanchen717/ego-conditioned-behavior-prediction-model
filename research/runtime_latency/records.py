"""Regenerate measured research records alongside the raw evidence."""
from pathlib import Path
import csv, json, os, sys
import numpy as np
from validate_steps import summary, rows
out=Path(os.environ['VE_WORK'])/'runtime-output'
records=out/'records'
versions=[
 ('profile','profile','e037fad8','frozen','single-worker instrumented reference'),
 ('profile','gram','2138e07','frozen','C++ structured Gram and constant regularizer'),
 ('profile','combined','83a0aff','gram','C++ lateral recurrence'),
 ('profile','geometry','e70575a','combined','cache static branch geometry'),
 ('repeat','repeat','e037fad8','frozen','five-scenario reference repeat'),
 ('repeat','validation','e70575a','combined','five-scenario geometry validation'),
 ('repeat','scoring','d5e7e70','geometry','share current-step geometry across scoring passes')]
data={}
for ref,v,commit,parent,change in versions:
    expected=3 if ref=='profile' else 5
    if len(list((out/v).glob('*/complete.json')))!=expected:continue
    r=summary(out/ref,out/v)
    signals=[j for p in (out/v).glob('*/steps.jsonl') for j in rows(p)]
    samples=[j for p in (out/v).glob('*/end_to_end.jsonl') for j in rows(p)]
    peak=max(x['gpu_memory_mib']['peak'] for x in signals)
    cpu=max(x['rss_kib'] for x in samples)/1024
    data[v]=dict(version=v,parent=parent,commit=commit,hypothesis=change,scope='diagnostic prefixes',steps=r['steps'],timed=r['timed'],**r['variant'],
                 speedup=r['speedup']['mean'],p95_speedup=r['speedup']['p95'],p99_speedup=r['speedup']['p99'],candidates=r['mean_candidates'],
                 max_score_error=r['max_score_error'],cpu_peak_mib=cpu,torch_peak_mib=peak,decision='diagnostic only',
                 mismatches=r['mismatches'],modules_s=r['modules_s'])
    (records/(v+'-detail.json')).write_text(json.dumps(r,indent=2))
with (records/'RUNTIME_EXPERIMENTS.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(next(iter(data.values()))))
    w.writeheader();w.writerows(data.values())
def put(name,lines):
    (records/name).write_text('\n'.join(lines)+'\n')
p=['# Runtime profiling','', 'One GPU 0 worker, three blocked-road prefixes and a five-prefix panel with low and high traffic. Start at public AbstractPlanner.compute_trajectory entry and stop on return. Drop five warm-up ticks and tick 6 in all arms. cProfile runs separately on tick 6 in the first baseline. Timing excludes instrumentation that hashes the returned pose and velocity arrays. Quantiles describe these short samples.','',
'| Arm | Timed ticks | Mean s | Median s | P90 s | P95 s | P99 s | Max s | Mean speedup |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,v in data.items():p.append('| {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |'.format(k,v['timed'],*[v[m] for m in ['mean','median','p90','p95','p99','max','speedup']]))
p+=['','## Whole-callback breakdown','', 'Frozen stage timers run inside the outer planner. The remainder includes the prior/native proposal, serialization, and callback overhead. The inner backbone timer is a feature lookup; actual NDPNet extraction takes place in the prior.','',
'| Arm | Stage | Mean ms | Callback share |','|---|---|---:|---:|']
for k in ['repeat','scoring']:
    if k in data:
        for n,t in sorted(data[k]['modules_s'].items(),key=lambda v:-v[1]):
            p.append(f"| {k} | {n} | {t*1000:.2f} | {t/data[k]['mean']:.1%} |")
p+=['','The profiler attributed 0.368 s, 0.147 s and 0.363 s to the LQR profile fits on the three profiled ticks. The parked footprint and edge-excursion checks together took about 3 ms per tick there. All individual function counts, including nested times, are available in the three step.prof files. Run python -m pstats on a file and sort by cumulative time.']
put('RUNTIME_PROFILING.md',p)
replay=json.loads((out/'tracker-replay.json').read_text())
v=data.get('scoring',data['validation'] if 'validation' in data else data['geometry'])
put('NUMERICAL_PARITY_REPORT.md',['# Numerical parity','',
 f"Identical-input replay produced {sum(r['values'] for r in replay):,} equal float64 tracked-state values over {sum(r['candidates'] for r in replay)} candidates. The smoke tests compare both structured designs and randomized steering batches, including zero candidates.",'',
 f"The {v['version']} diagnostic compared {v['steps']} iterations. Mismatch counts: {json.dumps(v['mismatches'])}. Maximum observed absolute score difference: {v['max_score_error']:.3g}. The trajectory digest covers time, rear-axle SE2 and rear-axle velocity. It does not cover all dynamic fields.",'',
 'Independent frozen runs produced raw candidate differences up to 1.37e-5 on the construction scenario and score differences up to 4.55e-7. Same-input replay isolates native tracker changes. Independent-run differences alone cannot identify the exact nondeterministic operation.'])
inter=out/'scoring-interplan80'
quality=json.loads((inter/'quality.json').read_text()) if (inter/'quality.json').exists() else None
ni=len(list((inter/'runs').glob('*/complete.json')))
nt=len(list((out/'test14/runs/accelerated').glob('*/complete.json')))
lines=['# VE-Hybrid runtime results','',f"Latest five-prefix arm: {v['version']} ({v['commit']}). Mean {v['mean']:.3f} s versus {data.get('repeat',v)['mean']:.3f} s. Mean speedup {v['speedup']:.3f}x. P95 {v['p95']:.3f} s. The 100 ms replanning target exceeds measured performance.",'',
f"Accelerated official coverage: {ni}/80 InterPlan, {nt}/272 Test14. "+('InterPlan results: '+json.dumps(quality['metrics_percent']) if quality else 'InterPlan aggregate pending.'),'',
'Frozen published scores: InterPlan 73.7192755, reactive Test14 83.7344140. The historical static-blocker comparator scored 74.7584583 and 83.6784529. These scores belong to the frozen planners.','',
'The A800 configurations used for single-worker timings and concurrent quality evaluation are recorded in the launch scripts. Scenario prefixes emphasize the first 18 callbacks and provide limited coverage of expensive later search refreshes. Full evaluation timings under concurrency serve a different endpoint.']
put('RUNTIME_BEST_RESULT.md',lines)
put('RUNTIME_FINAL_REPORT.md',lines+['','See PIPELINE.md for the call graph, RUNTIME_PROFILING.md for the full timing table, NUMERICAL_PARITY_REPORT.md for discrete decisions and identical-input tracking, CPP_MIGRATION_LOG.md for builds, and REPRODUCE.md for commands.'])
