"""Hold ego rollouts and forecasts fixed while auditing map/observation coverage."""
import os,json,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap
from research_planner import ResearchPlanner,get_drivable_area_map
from nuplan.planning.simulation.simulation_log import SimulationLog
token='9ba961ad7d17532f';root=bootstrap.REPO/'outputs/research/dev13_fast_stop6'/token
x=np.load(root/'first_step.npz',allow_pickle=True)
log=SimulationLog.load_data(next((bootstrap.REPO/'outputs/research/dev13_pdm4_cv'/token).glob('simulation_log/**/*.msgpack.xz')))
config=dict(name='map_coverage_check',prediction='cv',horizon=6,consistent_tracking=True,stopping_candidates=True,fast_generation=True,vectorized_occupancy=True)
f=bootstrap.OUTPUT/'map_config.json';f.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(f)
p=ResearchPlanner();p.initialize(log.planner.init);sample=log.simulation_history.data[0];ego=sample.ego_state
raw,_,full=p.generate(ego,sample.observation,sample.traffic_light_status)
np.testing.assert_allclose(full,x['tracked8'],rtol=0,atol=1e-9)
objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects};report=[]
for radius,all_objects in [(50,False),(150,False),(150,True)]:
 p.base._drivable_area_map=get_drivable_area_map(p.base._map_api,ego,radius)
 if all_objects:
  p.base._observation._map_radius=None
  p.base._observation.update(ego,sample.observation,list(sample.traffic_light_status),p.base._route_lane_dict)
 score=p.conditional_scores(full[:,:61],ego,x['predictions'],x['ids'].tolist(),objects)
 report.append(dict(map_radius=radius,all_observed_objects=all_objects,scores=score.tolist(),winner=int(score.argmax()),multi_metrics=p.scorer._multi_metrics.tolist(),observation_objects=len(p.base._observation[0].tokens),forecast_agents_missing_from_occupancy=[t for t in x['ids'] if t not in p.base._observation[0].tokens]))
(bootstrap.OUTPUT/'map_horizon_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
