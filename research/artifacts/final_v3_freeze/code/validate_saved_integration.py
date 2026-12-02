"""Controlled forecast intervention using a frozen planner and its saved first step."""
import os,sys,json,io,argparse,collections,collections.abc
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
p=argparse.ArgumentParser();p.add_argument('scenario',type=Path);p.add_argument('--source-code',required=True,type=Path);p.add_argument('--candidate',type=int);a=p.parse_args()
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
objects={o.track_token:o for o in sample.observation.tracked_objects.tracked_objects}
if a.candidate is None:
 planner.controlled_check(states,sample.ego_state,data['predictions'],data['ids'].tolist(),objects,cv)
else:
 index=a.candidate;assert 0<=index<len(states)
 ids=data['ids'].tolist();token=next(t for t in ids if t in planner.base._observation[0].tokens);j=ids.index(token)
 far=data['predictions'].copy();far[:,:,1:,:2]+=10000;hit=far.copy();n=states.shape[1];yaw=states[index,:,2]
 hit[index,j,1:n,:2]=states[index,1:,:2]+3.5*np.stack([np.cos(yaw[1:]),np.sin(yaw[1:])],-1);hit[index,j,1:n,2]=yaw[1:]
 outcomes=[]
 for prediction in (far,hit):
  scores=planner.conditional_scores(states,sample.ego_state,prediction,ids,objects)
  outcomes.append(dict(score=float(scores[index]),collision_compliance=float(planner.scorer._multi_metrics[0,index]),weighted=planner.scorer._weighted_metrics[:,index].tolist()))
 result=dict(candidate=index,token=token,far=outcomes[0],crossing=outcomes[1],full_candidate_pool=True,lattice_candidate=index in getattr(planner,'lattice_indices',[]))
 result['passed']=outcomes[0]['collision_compliance']>outcomes[1]['collision_compliance'] and outcomes[0]['score']>outcomes[1]['score'];assert result['passed'],result
 (bootstrap.OUTPUT/'controlled_integration.json').write_text(json.dumps(result,indent=2))
result=json.loads((bootstrap.OUTPUT/'controlled_integration.json').read_text());result.update(source=str(root),source_code=str(a.source_code.resolve()),horizon_s=config['horizon'],saved_candidates_and_cv_scores_match=True,scope='Controlled intervention on actual saved conditional model forecasts; not a benchmark score.')
(bootstrap.OUTPUT/'controlled_integration.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
