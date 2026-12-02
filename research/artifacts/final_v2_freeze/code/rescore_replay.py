"""Matched scorer ablation on saved forecasts, without rerunning the prediction model."""
import os,json,sys,io,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
replay=Path(sys.argv[1]);agreement=json.loads((replay/'replay_agreement.json').read_text());root=Path(agreement['source']);step=agreement['step'];log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
config=json.loads((root.parent/'config.json').read_text());config['prediction']='cv';file=bootstrap.OUTPUT/'rescore_config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
planner=ResearchPlanner();planner.initialize(log.planner.init)
for sample in log.simulation_history.data[:step+1]:planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
data=np.load(replay/f'replay_step_{step}.npz',allow_pickle=True);states=data['tracked8'][:,:41];objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects};records=[]
for threshold in [0.,.01]:
 planner.config['minimum_ttc_overlap_area']=threshold;planner.scorer=planner.new_scorer()
 scores=planner.conditional_scores(states,sample.ego_state,data['predictions'],data['ids'].tolist(),objects)
 record=dict(minimum_ttc_overlap_area_m2=threshold,selected=planner.choose(scores),scores=scores.tolist(),collision_compliance=planner.scorer._multi_metrics[0].tolist(),ttc_times_s=[float(x*.1) if np.isfinite(x) else None for x in planner.scorer._ttc_time_idcs]);records.append(record)
 if threshold==0:np.testing.assert_allclose(scores,data['scores'],rtol=0,atol=1e-8)
assert records[0]['collision_compliance']==records[1]['collision_compliance']
(bootstrap.OUTPUT/'ttc_rescore.json').write_text(json.dumps(dict(records=records,scope='Fixed saved candidates and per-candidate model forecasts; no closed-loop score claim.'),indent=2)+'\n');print([(r['minimum_ttc_overlap_area_m2'],r['selected'],r['scores'][21]) for r in records])
