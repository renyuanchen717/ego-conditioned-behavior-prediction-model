"""Fixed-input diagnosis of the one-second original-traffic collision guard."""
import os,json,sys,io,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
replay=Path(sys.argv[1]);agreement=json.loads((replay/'replay_agreement.json').read_text());root=Path(agreement['source']);step=agreement['step']
log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
config=json.loads((root.parent/'config.json').read_text());config['prediction']='cv';file=bootstrap.OUTPUT/'rescore_config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
p=ResearchPlanner();p.initialize(log.planner.init)
for sample in log.simulation_history.data[:step+1]:p.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
d=np.load(replay/f'replay_step_{step}.npz',allow_pickle=True);states=d['tracked8'][:,:41]
cv=p.score(states,sample.ego_state,p.base._observation);np.testing.assert_allclose(cv,d['cv_scores'],atol=1e-8,rtol=0)
times=p.scorer._collision_time_idcs.copy();objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects}
scores=p.conditional_scores(states,sample.ego_state,d['predictions'],d['ids'].tolist(),objects)
np.testing.assert_allclose(scores,d['scores'],atol=1e-8,rtol=0)
before=p.choose(scores);safe=times*.1>1.;guarded=scores*safe
p.scorer._multi_metrics[0]*=safe
p.scorer._collision_time_idcs=np.minimum(p.scorer._collision_time_idcs,np.where(safe,np.inf,times))
after=p.choose(guarded)
report=dict(source=str(root),step=step,original_selected=before,guarded_selected=after,original_score=float(scores[before]),original_candidate_guarded_score=float(guarded[before]),guarded_selected_score=float(guarded[after]),cv_collision_times_s=[float(t*.1) if np.isfinite(t) else None for t in times],safe_mask=safe.tolist(),scope='Same recorded input/candidates/E-NDPNet forecasts; original scores match exactly within1e-8. One-second guard changes scores and tie diagnostics. No closed-loop result is inferred.')
(bootstrap.OUTPUT/'nearfield_rescore.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
