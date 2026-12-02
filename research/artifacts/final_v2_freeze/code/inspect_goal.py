import os,json,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
from shapely.geometry import Point
root=bootstrap.REPO/'outputs/research/interdev_pdm4_cv/18089089fbd655a5-dlgloa'
log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
f=bootstrap.OUTPUT/'goal_inspection_config.json';f.write_text(json.dumps(dict(name='goal_inspect',prediction='cv',horizon=4)));os.environ['RESEARCH_CONFIG']=str(f)
p=ResearchPlanner();p.initialize(log.planner.init);s=log.simulation_history.data[0];p.generate(s.ego_state,s.observation,s.traffic_light_status)
goal=p.init.mission_goal;line=p.base._centerline.linestring;projection=line.project(Point(*goal.point.array));pose=p.base._centerline.interpolate(np.array([projection]),as_array=True)[0]
r=dict(goal=goal.serialize(),ego=s.ego_state.rear_axle.serialize(),distance=float(np.linalg.norm(goal.point.array-s.ego_state.rear_axle.point.array)),line_length=p.base._centerline.length,goal_projection=projection,goal_to_line_m=line.distance(Point(*goal.point.array)),nearest_heading=float(pose[2]),goal_heading=goal.heading)
print(json.dumps(r));(bootstrap.OUTPUT/'goal_geometry.json').write_text(json.dumps(r,indent=2))
