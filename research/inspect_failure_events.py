"""Describe observed collision events and preceding logged planner decisions."""
import argparse,os,json,io,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
p=argparse.ArgumentParser();p.add_argument('scenarios',nargs='+',type=Path);a=p.parse_args()
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import find_new_collisions
reports=[]
for root in a.scenarios:
 log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
 history=log.simulation_history.data;steps=[json.loads(x) for x in (root/'steps.jsonl').read_text().splitlines()]
 seen=set();events=[]
 for i,sample in enumerate(history):
  seen,new=find_new_collisions(sample.ego_state,sample.observation,seen)
  for token,data in new.items():
   decisions=[]
   for j in range(max(0,i-5),min(i+1,len(steps))):
    s=steps[j];k=s['selected'];decisions.append(dict(step=j,selected=k,cv_selected=s['cv_selected'],score=s['scores'][k],cv_score=s['cv_scores'][k],predicted_collision_s=s['collision_times_s'][k],predicted_ttc_s=s['ttc_times_s'][k],ego_speed_mps=history[j].ego_state.dynamic_car_state.speed))
   events.append(dict(step=i,time_since_start_s=(sample.ego_state.time_point.time_us-history[0].ego_state.time_point.time_us)/1e6,actor=token,collision_type=data.collision_type.name,actor_type=data.tracked_object_type.name,delta_v=data.collision_ego_delta_v,decisions=decisions))
 report=dict(source=str(root.resolve()),events=events,first_speed_mps=history[0].ego_state.dynamic_car_state.speed,last_speed_mps=history[-1].ego_state.dynamic_car_state.speed,observed_distance_m=float(sum(np.linalg.norm(b.ego_state.rear_axle.point.array-c.ego_state.rear_axle.point.array) for c,b in zip(history,history[1:]))),scope='Observed geometry and collision categories; lateral at-fault classification also depends on lane-change metrics. This is failure analysis, not planner input.')
 reports.append(report);print(root.name,json.dumps(report),flush=True)
(bootstrap.OUTPUT/'failure_events.json').write_text(json.dumps(reports,indent=2)+'\n')
