"""Rule-defined synthetic InterPlan cases on target-disjoint development bases."""
import os,json,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
from shapely.geometry import Point
rows=json.loads((bootstrap.REPO/'research/manifests/dev13.json').read_text());result=[]
for token in ['95cfa74b1fcb54d3','ef8005cdafb4536f','38f56cd2a9185f96']:
 row=next(x for x in rows if x['token']==token)
 root=bootstrap.REPO/'outputs/research/dev13_pdm4_cv'/token
 log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
 actual=SimulationLog.load_data(next((bootstrap.REPO/'outputs/research/obstacle_cv'/(token+'-s0')).glob('simulation_log/**/*.msgpack.xz')))
 f=bootstrap.OUTPUT/'obstacle_config.json';f.write_text(json.dumps(dict(name='obstacle_setup',prediction='cv',horizon=4)));os.environ['RESEARCH_CONFIG']=str(f)
 p=ResearchPlanner();p.initialize(actual.planner.init);sample=actual.simulation_history.data[0]
 p.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
 path=p.base._centerline;start=path.linestring.project(Point(*sample.ego_state.rear_axle.point.array))
 details={'special_scenario':{}}
 for i,(distance,offset,kind) in enumerate([(35.,0.,'overtake_parked_vehicle'),(35.,1.0,'nudge_around_parked_vehicle')]):
  pose=path.interpolate(np.array([start+distance]),as_array=True)[0]
  pose[:2]+=offset*np.array([-np.sin(pose[2]),np.cos(pose[2])])
  details['special_scenario'][str(i)]={'type':kind,'stopped_vehicle':[pose.tolist()],'roadblock_locations_to_spawn_agents':[]}
 for i in range(2):
  result.append(dict(row,token=token+'-s'+str(i),base_token=token,synthetic_development=True,modification_details=details,initial_ego_xy=sample.ego_state.rear_axle.point.array.tolist(),placement_start_time_us=sample.ego_state.time_point.time_us,placement_rule='35m ahead of actual InterPlan initial rear axle along route; offsets0m/1m'))
(bootstrap.REPO/'research/manifests/obstacle_dev6_v2.json').write_text(json.dumps(result,indent=2))
print('Created',len(result),'synthetic cases, no target bases')
