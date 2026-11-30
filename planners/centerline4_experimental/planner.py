import environment,bootstrap
import os,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.common.actor_state.state_representation import TimePoint
from ndp_mode_adapter.frozen_features import FrozenFeatures

from direct_dm2i_live_context import context
from endpnet import EForecast
from planner_experiments.risk import headings
from src.planners.pdm_planner.scoring.pdm_scorer import PDMScorer
from src.planners.pdm_planner.observation.pdm_observation_pred import PDMObservationPred
from src.planners.pdm_planner.utils.pdm_array_representation import state_array_to_ego_states
from pdm_candidates import PDMNative
from candidates import extend_candidates,refinements,contingencies,append
from selection import select,contingency_select
from fixed_checks import feasibility,native_argmax

class Observation8(PDMObservationPred):
 def _get_object_manager(self,*args,**kwargs):
  from horizon_extension import extend_boxes
  manager=super()._get_object_manager(*args,**kwargs)
  for kind,items in manager._dynamic_object_dxy.items():manager._dynamic_object_dxy[kind]=[extend_boxes(x) for x in items]
  return manager

class RADExperimentPlanner(AbstractPlanner):
 requires_scenario=False
 def __init__(self):
  self.arm=os.environ['AB_ARM'];assert self.arm in ('RT','RTV')
  self.sampling=TrajectorySampling(num_poses=80,interval_length=.1);self._future_trajectory_sampling=self.sampling;self.iteration=0;self.score_sampling=TrajectorySampling(num_poses=40,interval_length=.1)
 def name(self):return 'PDM_Conditional_'+self.arm
 def observation_type(self):return DetectionsTracks
 def initialize(self,init):
  from rad_expand import Expansion
  self.expansion=Expansion(init,self.arm=='RTV')
  self.mission_goal=np.array([init.mission_goal.x,init.mission_goal.y]);self.rad_position_history=[]
  self._map_api=init.map_api;self.generator=PDMNative(init,self.sampling);self.route=self.generator.base;self.scorer=PDMScorer(self.score_sampling)
  self.frozen=FrozenFeatures(os.environ['NDPNET_CHECKPOINT'],'cuda');self.conditioner=EForecast();self.signal_history=[]
  self.audit_dir=bootstrap.OUTPUT/'candidate_audits';self.audit_dir.mkdir(exist_ok=True);self.previous_endpoint=None
 def cheap(self,states,ego):
  r=self.route;s=PDMScorer(self.score_sampling);s._reset(states[:,:41],ego,None,r._centerline,r._route_lane_dict,r._drivable_area_map,self._map_api)
  s._calculate_ego_area();s._calculate_driving_direction_compliance();s._calculate_drivable_area_compliance();s._calculate_progress();s._calculate_is_comfortable()
  return s
 def condition(self,states,ego):
  plan=states[:,1:,:3].copy();p=ego.car_footprint.vehicle_parameters
  plan[:,:,:2]+=p.rear_axle_to_center*np.stack([np.cos(plan[:,:,2]),np.sin(plan[:,:,2])],-1)
  plan[:,:,:2]-=self.origin
  return torch.tensor(plan,dtype=torch.float32)
 def forecasts(self,states,ego):
  n=len(states);a=len(self.pick)
  if not a:return [[None] for _ in range(n)],np.zeros((n,1,0,2)),[]
  local,choices=self.conditioner.predict(self.full_f,self.condition(states,ego),self.ctx,self.target_ids)
  f=self.full_f;yaw=f['yaw'][self.pick].numpy();c=np.cos(yaw);s=np.sin(yaw);rot=np.stack([c,s,-s,c],-1).reshape(a,2,2)
  world=np.einsum('bnti,nij->bntj',local,rot)+f['origin'][self.pick].numpy()[None,:,None]+self.origin
  preds=[];signatures=[]
  for top in world:
   angle=headings(top,self.current,self.current_yaw);full=np.concatenate([self.current[:,None],top],1);head=np.concatenate([self.current_yaw[:,None],angle],1)
   preds.append([np.concatenate([full,head[...,None]],-1)]);signatures.append([top[:,14]])
  return preds,np.asarray(signatures),choices

 def evaluate_added(self,pool,ego,obs,lights):
  from pdm_pool_reuse import evaluate
  start=len(self.cache);states=pool['tracked'][start:]
  if not len(states):return
  pred,sigs,choices=self.forecasts(states,ego)
  mm,ww,pp=evaluate(self,states,ego,obs,lights,pred,self.target_ids,Observation8,verify=self.iteration==0 and start==0)
  cc=self.scorer._collision_time_idcs.copy().reshape(len(states),1)*.1;tt=self.scorer._ttc_time_idcs.copy().reshape(len(states),1)*.1
  mm=mm.reshape(mm.shape[0],len(states),1);ww=ww.reshape(ww.shape[0],len(states),1);pp=pp.reshape(len(states),1)
  for i in range(len(states)):self.cache.append(dict(mm=mm[:,i],ww=ww[:,i],pp=pp[i],collision=cc[i],ttc=tt[i],signature=sigs[i]))
 def select_pool(self,pool,ego):
  from rad_scoring import select_pool
  return select_pool(self,pool,ego)
 @torch.inference_mode()
 def compute_planner_trajectory(self,inp):
  import occupancy_cache,batch_pdm
  occupancy_cache._cache.clear();batch_pdm._bundle=None;start=time.time();self.cache=[]
  ego,obs=inp.history.current_state;lights=list(inp.traffic_light_data);self.current_lights=lights
  self.rad_position_history.append((ego.time_point.time_s,ego.rear_axle.point.array.copy()));self.rad_position_history=self.rad_position_history[-31:]
  pool=self.generator.generate(ego,obs,lights);native=pool['tracked'].copy()
  from lane_constraints import TurnCorridor
  if not hasattr(self,'turn_corridor'):self.turn_corridor=TurnCorridor(self,ego)
  # Preserve original T pool; RAD expansion is appended after T timing refinement.
  assert np.array_equal(pool['tracked'][:15],native)
  # Only physical/speed checks reject candidates; geometry is scored.
  if len(pool['tracked'])>15:
   mask,_=feasibility(self,pool,ego);keep=list(range(15))+[i for i in range(15,len(pool['tracked'])) if mask[i]]
   pool=dict(pool,raw=pool['raw'][keep],tracked=pool['tracked'][keep],metadata=[pool['metadata'][i] for i in keep])
  self.signal_history.append((ego.time_point.time_s,lights));self.signal_history=self.signal_history[-21:]
  self.ctx,self.origin=context(inp,self._map_api,self.signal_history)
  try:
   self.full_f=self.frozen.extract(self.ctx,max_targets=len(self.ctx['metadata']['ordered_track_ids']),target_types=(1,2,3))
  except ValueError as exc:
   if str(exc)!='No history-selected targets':raise
   self.full_f={'metadata':{'track_ids':[]}}
  ids=self.full_f['metadata']['track_ids'];objects={o.track_token:o for o in obs.tracked_objects.tracked_objects};lookup={u:i for i,u in enumerate(self.ctx['metadata']['ordered_track_ids'])}
  ag=self.ctx['data']['agent'];self.pick=[]
  for i,u in enumerate(ids):
   if u not in objects:continue
   j=lookup[u];typ=int(ag.type[j]);vel=ag.velocity[j,10,:2].numpy();speed=np.linalg.norm(vel)
   # Preserve parked / uncertain low-speed vehicles in observed/CV occupancy; never predict them away.
   if typ==1 and speed<.5:continue
   point=np.array([objects[u].center.x,objects[u].center.y]);distance=np.linalg.norm(pool['tracked'][:,::10,:2]-point,axis=-1).min()
   if distance<50:self.pick.append((float(distance),i))
  self.pick=[i for _,i in sorted(self.pick)[:24]];self.target_ids=[ids[i] for i in self.pick]
  self.current=np.array([[objects[t].center.x,objects[t].center.y] for t in self.target_ids]).reshape(-1,2);self.current_yaw=np.array([objects[t].center.heading for t in self.target_ids]);self.velocities=np.array([ag.velocity[lookup[t],10,:2].numpy() for t in self.target_ids]).reshape(-1,2)
  if self.target_ids:self.conditioner.prepare(self.full_f,self.ctx,self.target_ids,self._map_api,ego,self.origin)
  else:self.conditioner.last={}
  self.evaluate_added(pool,ego,obs,lights);selected,metrics=self.select_pool(pool,ego);initial_count=len(pool['tracked']);refine_count=0;tree_report=None
  if self.arm in ('RT','RTV'):
   feasible=np.flatnonzero(metrics['eligible']);seeds=sorted(feasible,key=lambda i:metrics['utility'][i],reverse=True)[:2]
   extra=refinements(self.generator,pool,seeds,ego)
   if extra is not None:
    mask,_=feasibility(self,extra,ego);keep=np.flatnonzero(mask).tolist()
    known=[x[:,:2] for x in pool['tracked']];unique=[]
    for i in keep:
     if any(np.linalg.norm(extra['tracked'][i,:,:2]-x,axis=-1).mean()<.15 for x in known):continue
     unique.append(i);known.append(extra['tracked'][i,:,:2])
    extra=dict(raw=extra['raw'][unique],tracked=extra['tracked'][unique],metadata=[extra['metadata'][i] for i in unique]) if unique else None
   pool=append(pool,extra);refine_count=0 if extra is None else len(extra['tracked'])
   self.evaluate_added(pool,ego,obs,lights);selected,metrics=self.select_pool(pool,ego)
  experiment=dict(kind=self.arm,baseline_selected=int(selected),T_candidates=len(pool['tracked']))
  pool,expansion_audit=self.expansion.expand(self,pool,ego,obs,lights)
  self.evaluate_added(pool,ego,obs,lights);selected,metrics=self.select_pool(pool,ego)
  from adaptive_risk import adapt
  selected,metrics,details=adapt(self,pool,selected,metrics,ego,obs,lights,Observation8)
  experiment.update(details);experiment['rad_expansion']=expansion_audit
  assert np.array_equal(pool['tracked'][:15],native)
  selected=int(selected);C=len(pool['tracked']);assert C==len(self.cache)
  # Official emergency-brake implementation, fed the selected candidate's worst observed infraction time.
  self.scorer._collision_time_idcs=np.min(metrics['collision'],axis=1)/.1;self.scorer._ttc_time_idcs=np.min(metrics['ttc'],axis=1)/.1
  brake_scores=np.full(C,-1.);brake_scores[selected]=1.
  force_brake=not bool(metrics['feasible'].any())
  if force_brake:self.scorer._collision_time_idcs[selected]=0.;self.scorer._ttc_time_idcs[selected]=0.
  brake=self.route._emergency_brake.brake_if_emergency(ego,brake_scores,self.scorer)
  if force_brake and brake is None:brake=self.route._emergency_brake._generate_trajectory(ego)
  times=[TimePoint(ego.time_point.time_us+i*100000) for i in range(81)]
  # Return the reference; benchmark controller performs the single rollout scored above.
  from checked_brake import choose as checked_brake
  brake_raw,brake_tracked,brake_audit=checked_brake(self,brake,pool,metrics,ego)
  if brake is None and not metrics['feasible'][selected]:raise RuntimeError('Selected candidate failed shared trajectory rules')
  executed_raw=pool['raw'][selected] if brake is None else brake_raw
  executed_tracked=pool['tracked'][selected] if brake is None else brake_tracked
  states=state_array_to_ego_states(executed_raw,times,ego.car_footprint.vehicle_parameters)
  trajectory=InterpolatedTrajectory(states)
  self.previous_endpoint=pool['tracked'][selected,10,:2].copy()
  from rad_scoring import audit_execution
  reference_geometry=audit_execution(self,trajectory,ego)
  predicted_execution=InterpolatedTrajectory(state_array_to_ego_states(executed_tracked,times,ego.car_footprint.vehicle_parameters))
  execution_geometry=audit_execution(self,predicted_execution,ego)
  execution_geometry['reference_geometry']=reference_geometry
  from src.planners.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
  execution_geometry['lane_audit']=self.turn_corridor.check(ego_states_to_state_array(predicted_execution.get_sampled_trajectory())[None],ego)[1]
  report=dict(brake_validation=brake_audit,predicted_next_state=executed_tracked[1].tolist(),raw_reference_next_state=executed_raw[1].tolist(),rad_scoring=metrics['rad_audit'],execution_geometry=execution_geometry,feasibility=metrics['feasibility_audit'],force_brake_no_feasible=force_brake,near_tie_epsilon=1e-4,experiment=experiment,iteration=self.iteration,arm=self.arm,candidates=C,original_candidates=15,lattice_candidates=initial_count-15,refinement_candidates=refine_count,contingency=tree_report,selected=selected,selected_id=pool['metadata'][selected]['candidate_id'],eligible_count=int(metrics['eligible'].sum()),safety_fallback=not bool(metrics['eligible'].any()),emergency_brake=brake is not None,target_ids=self.target_ids,stationary_vehicles_not_overridden=True,scoring_horizon_s=4,conditioning='candidate tracked ego center 8s future',execution='checked braking reference' if brake is not None else 'raw reference; single controller rollout scored',prediction_model='E-NDPNet Top1',relation=self.conditioner.last,worlds=['M2I_routed_top1'],scores=metrics['scores'].tolist(),selected_collision_times=[None if not np.isfinite(v) else float(v) for v in metrics['collision'][selected]],selected_ttc_times=[None if not np.isfinite(v) else float(v) for v in metrics['ttc'][selected]],elapsed_s=time.time()-start,no_future_GT=True,flow_planner_used=False)
  with (self.audit_dir/'frames.jsonl').open('a') as f:f.write(json.dumps(report,allow_nan=False)+'\n')
  if self.iteration==0:
   np.savez_compressed(self.audit_dir/'first_candidates.npz',raw=pool['raw'],tracked=pool['tracked'],scores=metrics['scores'],eligible=metrics['eligible'],admissible=metrics['feasible']);(self.audit_dir/'metadata.json').write_text(json.dumps(pool['metadata']));(bootstrap.OUTPUT/'first_frame.json').write_text(json.dumps(report,indent=2))
  if self.iteration%10==0:print(json.dumps(report),flush=True)
  p=bootstrap.OUTPUT/'heartbeat.tmp';p.write_text(json.dumps(dict(time=time.time(),iteration=self.iteration)));p.replace(bootstrap.OUTPUT/'heartbeat.json')
  occupancy_cache._cache.clear();batch_pdm._bundle=None;self.iteration+=1
  return trajectory





