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
config=dict(name='braking_inspection',prediction='cv',horizon=4,stopping_candidates=True,hard_stop=8.)
file=bootstrap.OUTPUT/'inspection_config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
p=ResearchPlanner();p.initialize(log.planner.init);first=log.simulation_history.data[0];ego=first.ego_state
raw,tracked,full=p.generate(ego,first.observation,first.traffic_light_status)
scores=p.score(tracked,ego,p.base._observation)
result=dict(token=root.name,scores=scores[-3:].tolist(),collision_times_s=(p.scorer._collision_time_idcs[-3:]*.1).tolist(),minimum_acceleration=full[-3:,:,5].min(axis=1).tolist(),maximum_lateral_acceleration=abs(full[-3:,:,3]*full[-3:,:,9]).max(axis=1).tolist(),distance=np.linalg.norm(tracked[-3:,-1,:2]-tracked[-3:,0,:2],axis=-1).tolist())
(bootstrap.OUTPUT/'brake8_inspection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
