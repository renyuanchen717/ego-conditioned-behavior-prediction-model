"""Inspect initial candidate availability without using future ground truth."""
import os,sys,json,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator
np.bool=np.bool_
import bootstrap
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
root=Path(sys.argv[1]);log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
config=dict(name='topology_inspection',prediction='cv',horizon=4,refresh_topology=True,adjacent_lanes=True)
config['lateral_offsets']=[-3.,-2.,-1.,1.,2.,3.]
file=bootstrap.OUTPUT/'inspection_config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
p=ResearchPlanner();p.initialize(log.planner.init);first=log.simulation_history.data[int(sys.argv[2])] if len(sys.argv)>2 else log.simulation_history.data[0];ego=first.ego_state
raw,tracked,full=p.generate(ego,first.observation,first.traffic_light_status)
scores=p.score(tracked,ego,p.base._observation);goal=p.init.mission_goal.point.array
gain=np.linalg.norm(ego.rear_axle.point.array-goal)-np.linalg.norm(tracked[:,-1,:2]-goal,axis=-1)
result=dict(token=root.name,candidates=len(raw),added_lanes=p.added_lanes,goal=goal.tolist(),scores=scores.tolist(),goal_gain_m=gain.tolist(),selected=int(scores.argmax()),candidate_metrics=p.scorer._multi_metrics.tolist(),progress_m=p.scorer._progress_raw.tolist())
(bootstrap.OUTPUT/(root.name+'_wide_'+(sys.argv[2] if len(sys.argv)>2 else '0')+'.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
