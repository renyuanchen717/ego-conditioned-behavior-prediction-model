"""Compare planner variants on the same 30 distinct development cases."""
import json,csv
from pathlib import Path
from summarize import summarize
R=Path(__file__).resolve().parents[1];root=R/'outputs/research'
groups={}
for group,files in {'ordinary13':['dev13'],'goals9':['interplan_dev3','goal_generalization6'],'parked6':['obstacle_dev6_v2'],'cones2':['cones_dev2']}.items():
 groups[group]={row['token'] for name in files for row in json.loads((R/'research/manifests'/f'{name}.json').read_text())}
experiments={
'adaptive_goal4':['dev13_adaptive_goal4','interdev_adaptive_goal4','goals_extra_adaptive_goal4','obstacle_adaptive_goal4','cones_adaptive_goal4'],
'adaptive_graph4':['dev13_adaptive_graph4','interdev_adaptive_graph4','goals_extra_adaptive_graph4','obstacle_adaptive_graph4','cones_adaptive_graph4'],
'adaptive_balanced4':['dev13_adaptive_balanced4','interdev17_adaptive_balanced4'],
'balanced3_cached':['dev13_balanced3_cached','interdev17_balanced3_cached'],
'balanced4_near1_target_informed':['dev13_balanced4_near1','interdev17_balanced4_near1'],
'balanced4_near2_target_informed':['dev13_balanced4_near2','interdev17_balanced4_near2'],
'balanced4_near2_ttc3_target_informed':['dev13_balanced4_near2_ttc3','interdev17_balanced4_near2_ttc3'],
'adaptive_graph4_robust_ttc':['dev13_graph_robust_ttc','interdev17_graph_robust_ttc']}
records=[]
for name,paths in experiments.items():
 summaries=[summarize(root/path) for path in paths];rows={row['token']:row for s in summaries for row in s['per_scenario']};record=dict(config=name,complete=all(s['complete'] for s in summaries))
 wanted=set().union(*groups.values())
 for group,tokens in dict(groups,distinct_development30=wanted).items():
  values=[rows[token]['score'] for token in tokens if token in rows]
  record[group+'_coverage']=f'{len(values)}/{len(tokens)}';record[group+'_score']=sum(values)/len(values) if len(values)==len(tokens) else None
 records.append(record)
 print(record)
output=R/'research/reports';(output/'selection_comparison.json').write_text(json.dumps(dict(scope='Target-disjoint development only; groups are small and hand-selected. Not a benchmark score or statistical generalization claim.',results=records),indent=2)+'\n')
with (output/'selection_comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
