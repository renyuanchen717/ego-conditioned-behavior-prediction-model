"""Strict closed-loop decision agreement for intended exact optimizations."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('optimized',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
keys=['selected','cv_selected','scores','cv_scores','multi_metrics','weighted_metrics','brake','selected_dynamics','raw_progress_m','collision_times_s','ttc_times_s']
protocol=json.loads((a.optimized/'protocol.json').read_text());cases=[]
for row in protocol['rows']:
 token=row['token'];left=a.reference/token;right=a.optimized/token
 assert (left/'complete.json').exists() and (right/'complete.json').exists(),token
 x=[json.loads(s) for s in (left/'steps.jsonl').read_text().splitlines()]
 y=[json.loads(s) for s in (right/'steps.jsonl').read_text().splitlines()]
 assert len(x)==len(y),(token,len(x),len(y))
 exact={k:all(u[k]==v[k] for u,v in zip(x,y)) for k in keys}
 cases.append(dict(token=token,steps=len(x),exact=exact))
 assert all(exact.values()),cases[-1]
report=dict(reference=str(a.reference),optimized=str(a.optimized),cases=cases,all_exact=True,total_steps=sum(c['steps'] for c in cases),scope='All logged candidate scores, decisions, dynamics and interaction metrics; timings excluded.')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
