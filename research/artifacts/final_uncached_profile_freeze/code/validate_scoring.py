"""Verify caching candidate geometry leaves all scorer outputs unchanged."""
import os,json,time,collections,collections.abc,io
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
report=[]
roots=sorted((bootstrap.REPO/'outputs/research/dev13_fast_stop4').glob('*/complete.json'))
for done in roots:
 root=done.parent;data=np.load(root/'first_step.npz',allow_pickle=True)
 if data['predictions'].ndim<4:continue
 log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
 sample=log.simulation_history.data[0];config=json.loads((root.parent/'config.json').read_text());config.update(prediction='cv',full_observation=True,observation_sample_res=1,compact_occupancy=True)
 f=bootstrap.OUTPUT/'scoring_config.json';f.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(f)
 planner=ResearchPlanner();planner.initialize(log.planner.init);planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
 states=data['tracked8'][:,:41];objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects};ids=data['ids'].tolist()
 results=[]
 for compact in (False,True):
  planner.config['reuse_scoring']=compact
  durations=[]
  for _ in range(3):
   began=time.perf_counter();scores=planner.conditional_scores(states,sample.ego_state,data['predictions'],ids,objects);durations.append(time.perf_counter()-began)
  results.append((scores,planner.scorer._multi_metrics.copy(),planner.scorer._weighted_metrics.copy(),planner.scorer._collision_time_idcs.copy(),planner.scorer._ttc_time_idcs.copy(),durations))
 a,b=results
 for x,y in zip(a[:5],b[:5]):np.testing.assert_array_equal(x,y)
 report.append(dict(token=root.name,exact_all_scores_metrics_times=True,same_winner=int(a[0].argmax())==int(b[0].argmax()),reference_s=float(np.median(a[5])),optimized_s=float(np.median(b[5]))))
 (bootstrap.OUTPUT/'scoring_agreement.json').write_text(json.dumps(report,indent=2))
 print(root.name,'passed',flush=True)
