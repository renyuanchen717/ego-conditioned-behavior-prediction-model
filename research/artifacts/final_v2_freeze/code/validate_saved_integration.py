"""Controlled forecast intervention using a frozen planner and its saved first step."""
import os,sys,json,io,argparse,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
p=argparse.ArgumentParser();p.add_argument('scenario',type=Path);p.add_argument('--source-code',required=True,type=Path);a=p.parse_args()
os.environ.setdefault('RESEARCH_REPO',str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(a.source_code.resolve()))
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
root=a.scenario.resolve();log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')));sample=log.simulation_history.data[0];data=np.load(root/'first_step.npz',allow_pickle=True)
assert data['predictions'].ndim==4,'A forecast-containing scene is required'
config=json.loads((root.parent/'config.json').read_text());config['prediction']='cv' # Model output is already captured; scorer configuration stays identical.
file=bootstrap.OUTPUT/'scorer_config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
planner=ResearchPlanner();planner.initialize(log.planner.init);raw,_,tracked=planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
np.testing.assert_array_equal(raw,data['raw']);np.testing.assert_array_equal(tracked,data['tracked8'])
states=tracked[:,:planner.score_sampling.num_poses+1];cv=planner.score(states,sample.ego_state,planner.base._observation);np.testing.assert_allclose(cv,data['cv_scores'],rtol=0,atol=1e-10)
objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects};planner.controlled_check(states,sample.ego_state,data['predictions'],data['ids'].tolist(),objects,cv)
result=json.loads((bootstrap.OUTPUT/'controlled_integration.json').read_text());result.update(source=str(root),source_code=str(a.source_code.resolve()),horizon_s=config['horizon'],saved_candidates_and_cv_scores_match=True,scope='Controlled intervention on actual saved conditional model forecasts; not a benchmark score.')
(bootstrap.OUTPUT/'controlled_integration.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
