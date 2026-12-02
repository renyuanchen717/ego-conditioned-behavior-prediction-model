import json
from pathlib import Path
import pandas as pd
base=Path('/mnt/d/nuPlan');out=base/'VE_hybrid/test14hard_reactive'
metrics=['score','no_ego_at_fault_collisions','time_to_collision_within_bound','ego_progress_along_expert_route']
def read(root,pattern):
 rows=[]
 for p in root.glob(pattern):
  token=json.loads(p.read_text())['token']
  for f in (p.parent/'aggregator_metric').glob('*.parquet'):
   d=pd.read_parquet(f);d=d[d.scenario==token]
   if len(d):rows.append(d.iloc[:1]);break
 return pd.concat(rows).drop_duplicates('scenario').set_index('scenario') if rows else pd.DataFrame()
f={'VE-hybrid':read(out,'runs/*/complete.json'),'RTV-G':read(base/'rad_paper_candidates/test14hard_CLR_RTV_G_r1/RTV','runs/*/complete.json'),'PDM-Closed':read(base/'rad_paper_candidates/test14hard_CLR_PDMClosed_r1/PDM','runs/*/complete.json')}
r={'completed':{k:len(v) for k,v in f.items()},'matched':None}
if all(len(v) for v in f.values()):
 common=sorted(set.intersection(*(set(v.index) for v in f.values())))
 r['matched']={'count':len(common),'metrics':{k:{m:float(v.loc[common,m].mean()*100) for m in metrics} for k,v in f.items()}}
out.mkdir(exist_ok=True);(out/'latest_comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
