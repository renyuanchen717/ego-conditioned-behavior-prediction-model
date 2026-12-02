"""Validate configurable TTC weighting against a recorded development decision."""
import json
import numpy as np
import bootstrap
from robust_ttc import ResearchScorer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
root=bootstrap.REPO/'outputs/research/dev13_adaptive_balanced4/6f8b93c7fa935f0c'
s=json.loads((root/'steps.jsonl').read_text().splitlines()[0]);records=[]
for weight in (None,5.,3.):
 p=ResearchScorer(TrajectorySampling(num_poses=40,interval_length=.1),ttc_weight=weight)
 p._multi_metrics=np.array(s['multi_metrics']);p._weighted_metrics=np.array(s['weighted_metrics']);p._progress_raw=np.array(s['raw_progress_m'])
 base=p._aggregate_scores();total=7+(5 if weight is None else weight)
 score=(total*base+p._multi_metrics.prod(0)*np.array(s['goal_reward']))/(total+1+2*bool(s['goal_topology_active']))
 expected=p._multi_metrics.prod(0)*(np.array([5,5 if weight is None else weight,2])@np.array(s['weighted_metrics'])+np.array(s['goal_reward']))/(total+1+2*bool(s['goal_topology_active']))
 np.testing.assert_allclose(score,expected,atol=1e-12,rtol=0)
 if weight in (None,5.):np.testing.assert_allclose(score,s['scores'],atol=1e-12,rtol=0)
 records.append(dict(ttc_weight=weight,selected=int(score.argmax()),scores=score.tolist()))
assert records[0]['selected']==15 and records[-1]['selected']==9
(bootstrap.OUTPUT/'ttc_weight_validation.json').write_text(json.dumps(dict(records=records,scope='Recorded development input; default and explicit5 preserve original scores;3 matches independent weighted sum.'),indent=2)+'\n');print('TTC weighting validation passed')
