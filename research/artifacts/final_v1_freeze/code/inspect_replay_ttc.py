"""Inspect predicted polygon intersections for a replayed TTC decision."""
import os,json,sys,io,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch,shapely
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from nuplan.planning.simulation.simulation_log import SimulationLog
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import BBCoordsIndex
replay=Path(sys.argv[1]);candidate=int(sys.argv[2]);time_index=int(sys.argv[3]);report=json.loads((replay/'replay_agreement.json').read_text());root=Path(report['source']);step=report['step']
log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')));sample=log.simulation_history.data[step];data=np.load(replay/f'replay_step_{step}.npz',allow_pickle=True);state=data['tracked8'][candidate,time_index];speed=float(np.hypot(*state[3:5]));coords=state_array_to_coords_array(state[None,None],sample.ego_state.car_footprint.vehicle_parameters)[0,0];coords[BBCoordsIndex.CENTER]=coords[BBCoordsIndex.FRONT_LEFT]
objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects};hits=[]
for offset in [0,3,6,9]:
 ego=shapely.Polygon(coords+speed*np.array([np.cos(state[2]),np.sin(state[2])])*offset*.1)
 for j,token in enumerate(data['ids'].tolist()):
  obj=objects[token];x,y,heading=data['predictions'][candidate,j,time_index+offset];c,s=np.cos(heading),np.sin(heading)
  corners=np.array([[1,1],[-1,1],[-1,-1],[1,-1],[1,1]])*np.array([obj.box.length,obj.box.width])/2
  agent=shapely.Polygon(corners@np.array([[c,s],[-s,c]])+[x,y])
  if ego.intersects(agent):
   future_s=(time_index+offset)*.1;cv=obj.center.point.array+obj.velocity.array*future_s
   hits.append(dict(token=token,ego_time_s=time_index*.1,projection_offset_s=offset*.1,agent_time_s=future_s,ego_speed_mps=speed,predicted_agent_xy=[float(x),float(y)],current_agent_xy=obj.center.point.array.tolist(),current_agent_velocity=obj.velocity.array.tolist(),constant_velocity_xy=cv.tolist(),forecast_vs_cv_distance_m=float(np.linalg.norm(np.array([x,y])-cv)),intersection_area_m2=float(ego.intersection(agent).area)))
output=dict(candidate=candidate,time_index=time_index,ego_speed_mps=speed,stopped_threshold_mps=.005,predicted_intersections=hits,scope='Geometry of model-predicted actors only; this does not assert counterfactual forecast error.')
(replay/'ttc_geometry.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
