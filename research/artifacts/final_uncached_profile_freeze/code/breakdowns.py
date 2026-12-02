"""Descriptive official-metric failures, separated from execution failures."""
import argparse,json
from pathlib import Path
from summarize import summarize
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();s=summarize(a.root)
rows=s['per_scenario'];assert rows,'No completed scenarios';groups={}
for row in rows:groups.setdefault(row['scenario_type'],[]).append(row)
metrics=['no_ego_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','ego_is_making_progress','time_to_collision_within_bound','ego_is_comfortable','lane_changes_to_goal','ego_sorts_stopped_vehicle','ego_sorts_construction_zone','ego_sorts_jaywalking_pedestrian']
def aggregate(items):
 return dict(n=len(items),mean_score=sum(x['score'] for x in items)/len(items),zero_score_tokens=[x['token'] for x in items if x['score']==0],metric_deficits={m:[dict(token=x['token'],value=x[m]) for x in items if m in x and x[m]<100-1e-7] for m in metrics})
report=dict(coverage=s['coverage'],complete=s['complete'],overall=aggregate(rows),by_type={k:aggregate(v) for k,v in groups.items()})
(a.root/'failure_breakdown.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:dict(n=v['n'],score=v['mean_score'],zeros=len(v['zero_score_tokens'])) for k,v in report['by_type'].items()},indent=2))
