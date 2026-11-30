import numpy as np
from fixed_checks import native_argmax

def choose(scores,geometry,ct,tt,travel,baseline,feasible=None):
 feasible=np.ones(len(scores),bool) if feasible is None else np.asarray(feasible,bool)
 safe=np.asarray(geometry)&feasible&(ct>2).all(-1)&(tt>2).all(-1)
 if safe[baseline] and scores[baseline]>0:return int(baseline),safe,'baseline_safe'
 if safe.any():
  ids=np.flatnonzero(safe)
  if scores[ids].max()>0:return native_argmax(scores,safe),safe,'safe_rerank'
  return int(ids[np.argmin(travel[ids])]),safe,'zero_score_minimum_travel'
 ids=np.flatnonzero(feasible)
 if not len(ids):return int(baseline),safe,'no_admissible_candidate_requires_checked_brake'
 best=max(ids,key=lambda i:(bool(geometry[i]),float(min(ct[i].min(),2)),float(min(tt[i].min(),2)),-float(travel[i])))
 return int(best),safe,'no_safe_candidate_minimum_risk'

def adapt(planner,pool,selected,metrics,ego,obs,lights,observation_cls):
 from pdm_pool_reuse import evaluate
 from planner_experiments.risk import headings
 n=len(planner.pick);states=pool['tracked'];trigger=bool(metrics['collision'][selected].min()<=3 or metrics['ttc'][selected].min()<=3 or metrics['scores'].max()<=1e-9);near=False;disagreement=0.;native=[]
 cond_one=None
 if n:
  f=planner.full_f;mu=f['mu'][planner.pick].numpy();prob=f['log_w'][planner.pick].exp().numpy();order=np.argsort(-prob,axis=-1);yaw=f['yaw'][planner.pick].numpy();c=np.cos(yaw);s=np.sin(yaw);rot=np.stack([c,s,-s,c],-1).reshape(n,2,2)
  for rank in [0,1]:
   modes=order[:,rank].copy()
   if rank:modes=np.where(prob[np.arange(n),modes]>=.1,modes,order[:,0])
   top=np.einsum('nti,nij->ntj',mu[np.arange(n),modes],rot)+f['origin'][planner.pick].numpy()[:,None]+planner.origin
   h=headings(top,planner.current,planner.current_yaw);native.append(np.concatenate([np.concatenate([planner.current[:,None],top],1),np.concatenate([planner.current_yaw[:,None],h],1)[...,None]],-1))
  cp,_,_=planner.forecasts(states[selected:selected+1],ego);cond_one=cp[0][0]
  ep=states[selected,:41,:2].copy();h=states[selected,:41,2];vp=ego.car_footprint.vehicle_parameters;ep+=vp.rear_axle_to_center*np.stack([np.cos(h),np.sin(h)],-1)
  cv=planner.current[:,None]+np.arange(41)[None,:,None]*.1*planner.velocities[:,None]
  distance=np.linalg.norm(cv-ep[None],axis=-1);near_agents=distance.min(-1)<5
  disagreement=float(np.linalg.norm(cond_one[:,:41,:2]-native[0][:,:41,:2],axis=-1)[near_agents].max()) if near_agents.any() else 0.
  velheading=np.arctan2(planner.velocities[:,1],planner.velocities[:,0]);cross=np.abs(np.sin(velheading-ego.center.heading))>.5
  near=bool((near_agents & cross).any());trigger=trigger or near or disagreement>2.
 audit=dict(triggered=bool(trigger),crossing_near=near,max_near_prediction_disagreement_m=disagreement,baseline_selected=int(selected))
 if not trigger:return selected,metrics,dict(audit,reason='unchanged_low_risk')
 cond,_,_=planner.forecasts(states,ego);worlds=[[None,*(native if n else [None,None]),c[0]] for c in cond]
 mm,ww,pp=evaluate(planner,states,ego,obs,lights,worlds,planner.target_ids,observation_cls,verify=planner.iteration==0)
 ct=planner.scorer._collision_time_idcs.copy().reshape(len(states),4)*.1;tt=planner.scorer._ttc_time_idcs.copy().reshape(len(states),4)*.1
 geometry=np.where(metrics['relaxation_mask'],True,(mm.reshape(mm.shape[0],len(states),4)[1:]>0).all((0,2))) & metrics['feasible'];travel=np.linalg.norm(np.diff(states[:,:21,:2],axis=1),axis=-1).sum(-1)
 choice,safe,reason=choose(metrics['utility'],geometry,ct,tt,travel,selected,metrics['feasible'])
 audit.update(reason=reason,safe_count=int(safe.sum()),changed=choice!=selected,selected_collision_s=[None if not np.isfinite(x) else float(x) for x in ct[choice]],selected_ttc_s=[None if not np.isfinite(x) else float(x) for x in tt[choice]])
 # Same official emergency brake; use selected stress-channel risk to trigger it.
 result=dict(metrics,collision=ct,ttc=tt,eligible=safe)
 return choice,result,audit
