"""Deterministic type-stratified development selection with target-time exclusion."""
import json,hashlib,sqlite3,os
from pathlib import Path
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db
R=Path(__file__).resolve().parents[1]
root=Path(os.environ['NUPLAN_DB_ROOT']).resolve()
rows=json.loads((R/'configs/test14hard_reactive_manifest.json').read_text())+json.loads((R/'configs/interplan80_manifest.json').read_text())+json.loads((R.parent/'nuplan/metadata/interplan335_manifest.json').read_text())
exclude={}
for row in rows:exclude.setdefault(row['log_name'],set()).add(row['token'].split('-')[0])
types={x['scenario_type'] for x in json.loads((R/'configs/test14hard_reactive_manifest.json').read_text())}
selected={};used_logs=set()
for path in sorted(root.glob('*.db'),key=lambda p:hashlib.sha256(p.name.encode()).hexdigest()):
 with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
  targets=[db.execute('select timestamp from lidar_pc where token=?',(bytes.fromhex(t),)).fetchone()[0] for t in exclude.get(path.stem,())]
 candidates=[row for typ in sorted(types-selected.keys()) for row in get_scenarios_from_db(str(path),None,[typ],None,include_invalid_mission_goals=False)]
 for row in sorted(candidates,key=lambda x:hashlib.sha256(x['token']).hexdigest()):
  token=row['token'].hex();typ=row['scenario_type'];ts=row['timestamp']
  if typ in selected or path.stem in used_logs or any(abs(ts-t)<65000000 for t in targets):continue
  selected[typ]=dict(token=token,log_name=path.stem,scenario_type=typ,timestamp=ts,protocol='reactive',target_min_separation_s=min([abs(ts-t)/1e6 for t in targets],default=None));used_logs.add(path.stem)
 if len(selected)==len(types):break
out=sorted(selected.values(),key=lambda x:x['scenario_type'])
print('Found',len(out),'missing types',sorted(types-selected.keys()),flush=True)
assert len(out)>=10
(R/'research/manifests/dev13.json').write_text(json.dumps(out,indent=2)+'\n')
print('Selected',len(out),'simulator-valid scenarios')
