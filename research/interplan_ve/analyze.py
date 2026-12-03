"""Analyze official per-scenario rows without rescoring any trajectory."""
import json,sys,os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
root=Path(sys.argv[1])
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((root/'scenario_manifest.json').read_text()); assert len({r['token'] for r in manifest})==len(manifest)==80
config=yaml.safe_load((Path(os.environ['INTERPLAN_ROOT'])/'interplan/planning/script/config/simulation/metric_aggregator/benchmark_weighted_average.yaml').read_text())['closed_loop_reactive_agents_weighted_average']
repo=Path(os.environ['ECP_ROOT']); v4={r['token']:r for r in json.loads((repo/'results/v4/interplan80/summary.json').read_text())['per_scenario']}
rtv=json.loads((repo/'results/per_scenario_metrics.json').read_text())
comparators={('rtvg' if 'RTV_G' in r['path'] else 'rtv'):{k.removeprefix('RTV_'):v for k,v in r['per_run'].items()} for r in rtv if r['path'].startswith('interplan80_')}
records=[]
for row in manifest:
 t=row['token'];p=root/'runs'/t
 if not (p/'complete.json').is_file():continue
 f=pd.read_parquet(next((p/'aggregator_metric').glob('*.parquet')))
 s=f[f.scenario==t];assert len(s)==1
 a=s.iloc[0];kind=a.scenario_type
 metrics=config['multiple_metrics'].get(kind,config['multiple_metrics']['default'])
 zeros=[m for m in metrics if m in a and a[m]==0]
 r=pd.read_parquet(p/'runner_report.parquet').iloc[0];assert r.succeeded
 records.append(dict(token=t,source_frame=t.split('-')[0],scenario_type=kind,score=100*a.score,zero_gates='|'.join(zeros),progress=100*a.ego_progress_along_expert_route,ttc=100*a.time_to_collision_within_bound,
                     planning_s=r.compute_trajectory_runtimes_mean,simulation_s=r.duration,v4=v4[t]['score'],**{k:v[t]['score'] for k,v in comparators.items()}))
f=pd.DataFrame(records);f.to_csv(out/'cases.csv',index=False)
groups=f.groupby('scenario_type').agg(n=('score','size'),zero_scores=('score',lambda a:(a==0).sum()),mean_score=('score','mean'),progress=('progress','mean'),ttc=('ttc','mean'),v4=('v4','mean'),rtvg=('rtvg','mean'),rtv=('rtv','mean'),planning_s=('planning_s','mean'))
groups.to_csv(out/'groups.csv')
print(groups.round(2).to_string())
print(f.loc[f.score.eq(0),'zero_gates'].value_counts().to_string())
print('Coverage',len(f),'distinct original frames',f.source_frame.nunique())
