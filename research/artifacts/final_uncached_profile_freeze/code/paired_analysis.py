"""Matched outcome and within-input ranking diagnostics, explicitly separating ties."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize import summarize
p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('conditional',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=summarize(a.reference);c=summarize(a.conditional)
reference={s['token']:s for s in r['per_scenario']};conditional={s['token']:s for s in c['per_scenario']}
assert reference.keys()==conditional.keys() and r['complete'] and c['complete']
rows=[];total=rank=winner=positive=brake=zero=0;spread=[]
for token,x in reference.items():
 y=conditional[token]
 rows.append(dict(token=token,reference=x['score'],conditional=y['score'],delta=y['score']-x['score'],metric_deltas={k:y[k]-v for k,v in x.items() if isinstance(v,(int,float)) and k in y}))
 for line in (a.conditional/token/'steps.jsonl').read_text().splitlines():
  s=json.loads(line);u=np.array(s['scores']);v=np.array(s['cv_scores']);total+=1
  if len(u):
   rank+=not np.array_equal(np.argsort(-u,kind='stable'),np.argsort(-v,kind='stable'))
   if max(u)>0 and max(v)>0:
    positive+=1;winner+=s['selected']!=int(v.argmax()) and not s['brake']
   else:zero+=1
   brake+=s['brake']
 file=a.conditional/token/'first_step.npz'
 if file.exists():
  forecasts=np.load(file,allow_pickle=True)['predictions']
  if forecasts.ndim==4:spread.append(dict(token=token,max_candidate_forecast_difference_m=float(np.max(np.linalg.norm(forecasts[:,:,:,:2]-forecasts[:1,:,:,:2],axis=-1)))))
report=dict(reference=str(a.reference),conditional=str(a.conditional),coverage=len(rows),reference_mean=r['metric_means']['score'],conditional_mean=c['metric_means']['score'],mean_delta=c['metric_means']['score']-r['metric_means']['score'],per_scenario=rows,within_input=dict(steps=total,ranking_changed_steps=int(rank),positive_score_steps=positive,executed_choice_changed_positive_steps=int(winner),zero_max_steps=zero,emergency_override_steps=int(brake)),first_step_forecast_spread=spread,interpretation='Within-input CV scores use the conditional run current observation. Closed-loop outcomes compare separate matched runs. Positive-score choice counts exclude zero-score tie-policy effects and emergency overrides. First-step forecast spread compares every candidate to candidate0.')
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['reference_mean','conditional_mean','mean_delta','within_input']}))
