"""Test candidate availability at the hard collision scene; no future labels used."""
import os,json,collections,collections.abc
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap
from research_planner import ResearchPlanner
from rule_candidates import free_flow_references
from nuplan.planning.simulation.simulation_log import SimulationLog
root=bootstrap.REPO/'outputs/research/dev13_pdm4_cv/ff0c8ee7de3952a5'
log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
f=bootstrap.OUTPUT/'evasive_config.json';f.write_text(json.dumps(dict(name='evasive_check',prediction='cv',horizon=4,consistent_tracking=True,stopping_candidates=True,fast_generation=True)));os.environ['RESEARCH_CONFIG']=str(f)
p=ResearchPlanner();p.initialize(log.planner.init);sample=log.simulation_history.data[0];ego=sample.ego_state
raw,_,full=p.generate(ego,sample.observation,sample.traffic_light_status)
extra=free_flow_references(p.base,ego,raw.shape[-1]);rollout=p.simulator.simulate_proposals(extra,ego)
all_states=np.concatenate([full,rollout]);scores=p.score(all_states[:,:41],ego,p.base._observation)
result=dict(scores=scores.tolist(),winner=int(scores.argmax()),multi_metrics=p.scorer._multi_metrics.tolist(),collision_times_s=(p.scorer._collision_time_idcs*.1).tolist(),max_lateral_accel=abs(all_states[:,:,3]*all_states[:,:,9]).max(1).tolist(),min_accel=all_states[:,:,5].min(1).tolist())
(bootstrap.OUTPUT/'evasive_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
