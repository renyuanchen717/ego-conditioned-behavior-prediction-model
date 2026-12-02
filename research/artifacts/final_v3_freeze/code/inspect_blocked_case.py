"""Inspect available candidates and nearby map lanes in an observed blockage."""
import os,sys,json,io,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
from shapely.geometry import Point
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]);step=int(sys.argv[2]);log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
free_flow='--free-flow' in sys.argv;suffix='_free' if free_flow else ''
c=json.loads((root.parent/'config.json').read_text());c['prediction']='cv'
f=bootstrap.OUTPUT/'inspection_config.json';f.write_text(json.dumps(c));os.environ['RESEARCH_CONFIG']=str(f)
p=ResearchPlanner();p.initialize(log.planner.init)
for index,sample in enumerate(log.simulation_history.data[:step+1]):
 if free_flow and index==step:p.config.update(free_flow_candidates=True)
 raw,_,tracked=p.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
states=tracked[:,:41];ego=sample.ego_state;origin=ego.rear_axle.point.array
scores=p.score(states,ego,p.base._observation);near=p.base._map_api.get_proximal_map_objects(ego.rear_axle.point,20,[L.LANE,L.LANE_CONNECTOR]);lanes=[]
fig,ax=plt.subplots(figsize=(8,8))
for layer in near:
 for lane in near[layer]:
  line=lane.baseline_path.linestring;point=line.interpolate(line.project(Point(*origin)));pose=min(lane.baseline_path.discrete_path,key=lambda x:(x.x-point.x)**2+(x.y-point.y)**2)
  angle=float(np.arctan2(np.sin(pose.heading-ego.rear_axle.heading),np.cos(pose.heading-ego.rear_axle.heading)))
  lanes.append(dict(id=lane.id,on_route=lane.id in p.base._route_lane_dict,heading_difference_rad=angle,distance_m=float(line.distance(Point(*origin)))))
  xy=np.asarray(lane.polygon.exterior.coords)[:,:2]-origin;ax.plot(xy[:,0],xy[:,1],color='.7',lw=.7)
for obj in sample.observation.tracked_objects:
 xy=np.asarray(obj.box.geometry.exterior.coords)[:,:2]-origin;ax.fill(xy[:,0],xy[:,1],color='tab:red',alpha=.35)
for i,state in enumerate(states):
 xy=state[:,:2]-origin;ax.plot(xy[:,0],xy[:,1],alpha=.55,color='tab:blue' if scores[i]>0 else 'tab:orange')
xy=np.asarray(ego.car_footprint.geometry.exterior.coords)[:,:2]-origin;ax.fill(xy[:,0],xy[:,1],color='black',alpha=.5)
ax.set(xlim=(-25,25),ylim=(-25,25),xlabel='World-axis X relative to ego (m)',ylabel='World-axis Y relative to ego (m)',title=f'{root.name}, step{step}: rule candidates');ax.set_aspect('equal');fig.tight_layout();fig.savefig(bootstrap.OUTPUT/(root.name+suffix+'_candidates.png'),dpi=180)
record=dict(source=str(root),step=step,ego_speed_mps=ego.dynamic_car_state.speed,blockers=p.blockers,added_lanes=p.added_lanes,nearby_lanes=lanes,candidates=len(states),cv_scores=scores.tolist(),cv_metrics=p.scorer._multi_metrics.tolist(),progress_m=p.scorer._progress_raw.tolist(),scope='Current map/observations and generated proposals only. Nearby lanes do not prove a dynamically feasible maneuver exists. Candidate assessment here uses original traffic.')
record['free_flow_candidate_expansion']=free_flow
(bootstrap.OUTPUT/(root.name+suffix+'_candidates.json')).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
