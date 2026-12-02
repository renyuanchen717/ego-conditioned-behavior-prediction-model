import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
METRICS=['score','no_ego_at_fault_collisions','time_to_collision_within_bound','ego_progress_along_expert_route','drivable_area_compliance','driving_direction_compliance','ego_is_comfortable','ego_is_making_progress','speed_limit_compliance','lane_changes_to_goal','ego_sorts_stopped_vehicle','ego_sorts_construction_zone','ego_sorts_jaywalking_pedestrian']
def summarize(root):
 protocol=json.loads((root/'protocol.json').read_text());rows=protocol['rows'];results=[];steps=[];wall=[];cold=[];failures=[]
 for row in rows:
  d=root/row['token']
  if not (d/'complete.json').exists():
   failures.append({'token':row['token'],'error':json.loads((d/'error.json').read_text()) if (d/'error.json').exists() else 'pending'})
   continue
  files=list((d/'aggregator_metric').glob('*.parquet'))
  frame=pd.read_parquet(files[-1]);frame=frame[frame.log_name.notna()]
  assert len(frame)==1
  v=frame.iloc[0];assert v['scenario']==row['token']
  results.append(dict(token=row['token'],log_name=row['log_name'],scenario_type=v['scenario_type'],**{m:float(v[m])*100 for m in METRICS if m in v.index and pd.notna(v[m])}))
  records=[json.loads(line) for line in (d/'steps.jsonl').read_text().splitlines()]
  steps+=records[5:]
  if (d/'latency_wall.json').exists():
   runtimes=json.loads((d/'latency_wall.json').read_text());wall+=runtimes[5:];cold+=runtimes[:1]
 def stats(x):return dict(n=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),mean=float(np.mean(x))) if len(x) else None
 summary=dict(config=protocol['config'],benchmark=protocol['benchmark'],coverage=dict(completed=len(results),expected=len(rows),failures=failures),complete=len(results)==len(rows),metric_means={m:float(np.mean([r[m] for r in results if m in r])) for m in METRICS if any(m in r for r in results)},metric_coverage={m:sum(m in r for r in results) for m in METRICS if any(m in r for r in results)},latency_wall_s=stats(wall),cold_first_step_wall_s=stats(cold),latency_steps_s=stats([s['total_s'] for s in steps]),timing_breakdown_s={key:stats([s['timing'].get(key,0) for s in steps]) for key in sorted({k for s in steps for k in s['timing']})},warmup_excluded_per_scenario=5,mean_candidates=float(np.mean([s['candidates'] for s in steps])) if steps else None,changed_from_cv_fraction=float(np.mean([s['selected']!=s['cv_selected'] for s in steps])) if steps else None,reactor_steps=sum(bool(s['reactors']) for s in steps),measured_steps=len(steps),per_scenario=results)
 summary['candidate_count_distribution']={str(k):v for k,v in sorted(Counter(s['candidates'] for s in steps).items())}
 summary['forecast_target_count_distribution']={str(k):v for k,v in sorted(Counter(s.get('targets',0) for s in steps).items())}
 summary['forecast_target_count_stats']=stats([s.get('targets',0) for s in steps])
 (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('roots',nargs='+',type=Path);a=p.parse_args()
 for root in a.roots:
  s=summarize(root);print(root.name,json.dumps({k:s[k] for k in ['complete','coverage','metric_means','latency_wall_s','latency_steps_s','changed_from_cv_fraction','reactor_steps']}))
