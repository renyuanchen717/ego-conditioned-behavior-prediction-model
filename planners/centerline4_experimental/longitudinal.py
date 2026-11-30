import numpy as np

def speed_profile(base,v0,mode):
 v=np.zeros(81);v[0]=v0;a=0.
 for i in range(1,81):
  t=i*.1
  if mode=='early_slow':factor=.6
  elif mode=='slow_recover':factor=.5 if t<3 else min(1.,.5+(t-3)/4)
  elif mode=='delay_release':factor=0. if t<2 else min(1.,(t-2)/3)
  elif mode=='stop':factor=0.
  else:raise ValueError(mode)
  desired=np.clip((base[i]*factor-v[i-1])*.9,-3.,1.5);a+=np.clip(desired-a,-.2,.2);v[i]=max(0.,v[i-1]+a*.1)
 return v

def generate(generator,pool,ids,ego):
 from candidates import array_from_xy,feasible
 raw=[];meta=[];limit=float(generator.base._get_starting_lane(ego).speed_limit_mps or 15.)
 for idx in ids:
  state=pool['tracked'][idx];arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(state[:,:2],axis=0),axis=-1))];keep=np.r_[True,np.diff(arc)>1e-6];arc=arc[keep];xy=state[keep,:2]
  if len(arc)<2:continue
  base=np.linalg.norm(state[:,3:5],axis=-1)
  for mode in ['early_slow','slow_recover','delay_release','stop']:
   v=speed_profile(base,float(ego.dynamic_car_state.speed),mode);dist=np.r_[0,np.cumsum((v[1:]+v[:-1])*.05)]
   if dist[-1]>arc[-1]+1e-6:continue
   points=np.stack([np.interp(dist,arc,xy[:,k]) for k in [0,1]],-1);r=array_from_xy(points,ego)
   # Retain the path's heading at stopped points instead of resetting orientation to initial ego heading.
   r[:,2]=np.interp(dist,arc,np.unwrap(state[keep,2]));r[:,9]=np.gradient(r[:,2],.1);r[:,10]=np.gradient(r[:,9],.1)
   raw.append(r);meta.append(dict(candidate_id=f'long_{idx}_{mode}',source='longitudinal_profile',parent=int(idx),profile=mode))
 if not raw:return None
 raw=np.array(raw);tracked=generator.simulator.simulate_proposals(raw,ego);known=[x[:,:2] for x in pool['tracked']];keep=[]
 for i in range(len(raw)):
  jerk=np.linalg.norm(np.diff(tracked[i,2:,5:7],axis=0)/.1,axis=-1).max()
  if not feasible(tracked[i],raw[i],ego,limit) or jerk>5.:continue
  if any(np.linalg.norm(tracked[i,:,:2]-x,axis=-1).mean()<.15 for x in known):continue
  keep.append(i);known.append(tracked[i,:,:2])
 return dict(raw=raw[keep],tracked=tracked[keep],metadata=[meta[i] for i in keep]) if keep else None
