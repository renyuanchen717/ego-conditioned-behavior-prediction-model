"""Read-only token/count/temporal separation audit; never reads result scores."""
import json,sqlite3,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];dbroot=Path(os.environ['NUPLAN_DB_ROOT'])
sources={'test14':R/'configs/test14hard_reactive_manifest.json','interplan80':R/'configs/interplan80_manifest.json','interplan335':R.parent/'nuplan/metadata/interplan335_manifest.json','dev13':R/'research/manifests/dev13.json','interdev':R/'research/manifests/interplan_dev6.json','obstacles':R/'research/manifests/obstacle_dev6_v2.json','cones':R/'research/manifests/cones_dev2.json','latency':R/'research/manifests/latency5.json'}
sources['goal_generalization']=R/'research/manifests/goal_generalization6.json'
sources['crosswise']=R/'research/manifests/crosswise_development3.json'
cache={};data={}
def timestamp(row):
 key=(row['log_name'],row['token'].split('-')[0])
 if key not in cache:
  with sqlite3.connect((dbroot/(key[0]+'.db')).resolve().as_uri()+'?mode=ro',uri=True) as db:
   value=db.execute('SELECT timestamp FROM lidar_pc WHERE token=?',(bytes.fromhex(key[1]),)).fetchone()
   assert value is not None,key
   cache[key]=value[0]
 return cache[key]
for name,path in sources.items():
 rows=json.loads(path.read_text());assert len({r['token'] for r in rows})==len(rows)
 data[name]=[dict(token=r['token'],log_name=r['log_name'],timestamp=timestamp(r)) for r in rows]
for key,n in [('test14',272),('interplan80',80),('interplan335',335),('dev13',13)]:assert len(data[key])==n
checks=[]
for group in ['dev13','interdev','obstacles','cones','latency','goal_generalization','crosswise']:
 for r in data[group]:
  target=data['test14']+data['interplan80']+(data['interplan335'] if group!='interdev' else [])
  distances=[abs(r['timestamp']-t['timestamp'])/1e6 for t in target if r['log_name']==t['log_name']]
  separation=min(distances) if distances else None
  assert separation is None or separation>=65,(r,separation)
  checks.append(dict(group=group,token=r['token'],minimum_separation_s=separation,excluded_interplan335=group!='interdev'))
report=dict(counts={k:len(v) for k,v in data.items()},unique_log_counts={k:len({r['log_name'] for r in v}) for k,v in data.items()},database_tokens_verified=True,temporal_exclusion_seconds=65,log_disjoint=False,checks=checks)
(R/'research/reports/manifest_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['counts']))
