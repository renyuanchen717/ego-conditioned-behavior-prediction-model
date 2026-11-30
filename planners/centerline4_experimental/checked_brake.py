import numpy as np
from src.planners.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
from candidate_rules import check

def choose(planner,brake,pool,metrics,ego):
 if brake is None:return None,None,dict(triggered=False)
 raw=ego_states_to_state_array(brake.get_sampled_trajectory())[None]
 # Truncate overshoot/reversal of official straight braking at its first non-positive forward speed.
 velocity=raw[0,:,3];stop=np.flatnonzero(velocity<=0)
 if len(stop):
  k=int(stop[0]);raw[0,k+1:,:3]=raw[0,k,:3];raw[0,k:,3:]=0.
 tracked=planner.generator.simulator.simulate_proposals(raw,ego)
 valid,audit=check(planner,dict(raw=raw,tracked=tracked),ego)
 if valid[0]:return raw[0],tracked[0],dict(triggered=True,replacement='checked_official_brake',rules=audit)
 ids=[i for i,m in enumerate(pool['metadata']) if m.get('emergency_candidate') and metrics['feasible'][i]]
 if not ids:raise RuntimeError('No rule-compliant emergency trajectory: refusing unchecked geometry/signal/speed fallback')
 def key(i):return (min(float(np.min(metrics['collision'][i])),4.),min(float(np.min(metrics['ttc'][i])),4.),-np.linalg.norm(pool['tracked'][i,-1,3:5]),-np.linalg.norm(np.diff(pool['tracked'][i,:,:2],axis=0),axis=1).sum())
 j=max(ids,key=key)
 return pool['raw'][j],pool['tracked'][j],dict(triggered=True,replacement='centerline_brake',candidate_id=pool['metadata'][j]['candidate_id'],official_rejected_audit=audit)
