import json
from pathlib import Path
import pandas as pd
base=Path('/mnt/d/nuPlan');out=base/'VE_hybrid/interplan80'
metrics=['score','no_ego_at_fault_collisions','time_to_collision_within_bound','ego_progress_along_expert_route','drivable_area_compliance','speed_limit_compliance']
def read(root):
 rows=[]
 for p in root.glob('runs/*/complete.json'):
  token=json.loads(p.read_text())['token']
  for f in (p.parent/'aggregator_metric').glob('*.parquet'):
   d=pd.read_parquet(f);d=d[d.scenario==token]
   if len(d):rows.append(d.iloc[:1]);break
 return pd.concat(rows).drop_duplicates('scenario').set_index('scenario') if rows else pd.DataFrame()
ids={r['token'] for r in json.loads((out/'scenario_manifest.json').read_text())};assert len(ids)==80
frames={'VE-hybrid':read(out),'RTV-G':read(base/'rad_paper_candidates/interplan80_PDM_ENDPNetRTV_G_r1/RTV'),'PDM-Closed':pd.read_csv(base/'rad_paper_candidates/interplan335_PDMClosed_r1/subset80/scores80_complete.csv').set_index('scenario'),'Flow Planner':pd.read_csv(base/'FlowPlanner_C0_benchmark/interplan335_official/scores.csv').set_index('scenario')}
for k,f in frames.items():
 frames[k]=f.loc[f.index.isin(ids)]
 assert not frames[k].index.duplicated().any()
r={'completed':{k:len(v) for k,v in frames.items()},'matched':None}
if all(len(v) for v in frames.values()):
 common=sorted(set.intersection(*(set(v.index) for v in frames.values())))
 r['matched']={'count':len(common),'metrics':{k:{m:float(v.loc[common,m].mean()*100) for m in metrics} for k,v in frames.items()}}
r['matched_by_baseline']={}
if len(frames['VE-hybrid']):
 for name in ['PDM-Closed','RTV-G','Flow Planner']:
  common=sorted(set(frames['VE-hybrid'].index)&set(frames[name].index))
  r['matched_by_baseline'][name]={'count':len(common),'metrics':{k:{m:float(frames[k].loc[common,m].mean()*100) for m in metrics} for k in ['VE-hybrid',name]}}
(out/'latest_comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
