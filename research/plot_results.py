"""Export full-benchmark comparisons and isolated latency as a standalone figure."""
import argparse,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser();p.add_argument('report',type=Path);a=p.parse_args()
report=json.loads((a.report/'measured_results.json').read_text())
with (a.report/'scenario_results.csv').open() as f:rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,3,figsize=(15,4.5))
for ax,name,title in zip(axes[:2],['test14','interplan'],['Test14-hard reactive (272)','InterPlan (80)']):
 data=[r for r in rows if r['benchmark']==name]
 x=[float(r['pdm_local_score']) for r in data];y=[float(r['score']) for r in data]
 ax.scatter(x,y,s=20,alpha=.55);ax.plot([0,100],[0,100],color='.5',lw=1)
 ax.set(xlim=(-2,102),ylim=(-2,102),xlabel='Locally reproduced PDM score',ylabel='Frozen conditional planner score',title=title)
 ax.set_aspect('equal')
latency=report['isolated_latency'];stages=latency['timing_breakdown_s'];names=list(stages)
median=[stages[n]['median']*1000 for n in names];p95=[stages[n]['p95']*1000 for n in names]
y=np.arange(len(names));axes[2].barh(y-.16,median,height=.3,label='Median');axes[2].barh(y+.16,p95,height=.3,label='p95',alpha=.7)
axes[2].set_yticks(y,[n.replace('_',' ') for n in names]);axes[2].invert_yaxis();axes[2].set(xlabel='Milliseconds (stages are not additive at p95)',title=f"Isolated end-to-end p95: {latency['latency_wall_s']['p95']*1000:.1f} ms");axes[2].legend()
fig.tight_layout();fig.savefig(a.report/'benchmark_and_latency.png',dpi=180);fig.savefig(a.report/'benchmark_and_latency.pdf')
