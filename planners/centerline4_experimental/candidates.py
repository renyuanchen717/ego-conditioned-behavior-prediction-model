import numpy as np
from shapely.geometry import Point,LineString
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from src.planners.pdm_planner.utils.pdm_array_representation import state_array_to_ego_states
from nuplan.common.actor_state.state_representation import TimePoint

DT=.1;T=np.arange(81)*DT

def smooth(u):
 u=np.clip(u,0,1);return u**3*(10-15*u+6*u*u)
def array_from_xy(xy,ego):
 out=np.zeros((81,11));out[:,:2]=xy
 velocity=np.gradient(xy,DT,axis=0);heading=np.arctan2(velocity[:,1],velocity[:,0]);heading[np.linalg.norm(velocity,axis=-1)<.05]=ego.rear_axle.heading
 out[:,2]=heading;out[:,3:5]=velocity;out[:,5:7]=np.gradient(velocity,DT,axis=0)
 out[:,9]=np.gradient(np.unwrap(heading),DT);out[:,10]=np.gradient(out[:,9],DT)
 out[0,:3]=[ego.rear_axle.x,ego.rear_axle.y,ego.rear_axle.heading]
 return out

def feasible(tracked,raw,ego,speed_limit):
 speed=np.linalg.norm(tracked[:,3:5],axis=-1);acc=np.linalg.norm(tracked[:,5:7],axis=-1)
 lat=speed*np.abs(tracked[:,9]);track=np.linalg.norm(tracked[:,:2]-raw[:,:2],axis=-1)
 return bool(np.isfinite(tracked).all() and speed.max()<=max(ego.dynamic_car_state.speed,speed_limit+.5)+.1 and acc[2:].max()<4.5 and lat[2:].max()<4. and track.max()<3.)

def linepoints(line,progress):
 return np.array([[line.interpolate(float(s)).x,line.interpolate(float(s)).y] for s in progress])

def extend_candidates(generator,generated,ego):
 base=generator.base;lane=base._get_starting_lane(ego);ref=LineString([[p.x,p.y] for p in base._centerline.discrete_path]);start=ref.project(Point(ego.rear_axle.x,ego.rear_axle.y))
 limit=float(lane.speed_limit_mps or 15.);v0=float(ego.dynamic_car_state.speed)
 specs=[]
 # True adjacent lane relations, not arbitrary nearby lanes or reverse-direction roads.
 adjacent=getattr(lane,'adjacent_edges',(None,None))
 for side,other in zip(('left','right'),adjacent):
  if other is None:continue
  pts=base._get_discrete_centerline(other)
  if len(pts)<2:continue
  line=LineString([[p.x,p.y] for p in pts]);u=line.project(Point(ego.rear_axle.x,ego.rear_axle.y))
  tangent=np.array(line.interpolate(min(u+1,line.length)).coords[0])-np.array(line.interpolate(max(u-1,0)).coords[0])
  if np.dot(tangent,[np.cos(ego.rear_axle.heading),np.sin(ego.rear_axle.heading)])<=0:continue
  for onset in (0.,1.5):
   for duration in (3.,4.5):
    for fraction in (.6,1.):specs.append(dict(kind='lane_change_'+side,line=line,start=u,onset=onset,duration=duration,fraction=fraction,lane_id=other.id,offset=0.))
 for offset in (-1.5,-.8,.8,1.5):
  for fraction in (.6,1.):specs.append(dict(kind='bypass_left' if offset>0 else 'bypass_right',line=ref,start=start,onset=.5,duration=2.,fraction=fraction,lane_id=lane.id,offset=offset))
 raws=[];meta=[]
 for spec in specs:
  vel=np.zeros(81);vel[0]=v0;a=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
  for t in range(1,81):
   desired=np.clip((limit*spec['fraction']-vel[t-1])*.8,-3.,1.5);a+=np.clip(desired-a,-.2,.2);vel[t]=max(0.,vel[t-1]+a*.1)
  distance=np.concatenate([[0],np.cumsum((vel[1:]+vel[:-1])*.05)])
  if start+distance[-1]>=ref.length-1 or spec['start']+distance[-1]>=spec['line'].length-1:continue
  axy=linepoints(ref,start+distance);bxy=linepoints(spec['line'],spec['start']+distance)
  blend=smooth((T-spec['onset'])/spec['duration'])
  if spec['offset']:
   tangent=np.gradient(axy,axis=0);norm=np.linalg.norm(tangent,axis=-1).clip(.01);normal=np.stack([-tangent[:,1],tangent[:,0]],-1)/norm[:,None]
   blend=blend*(1-smooth((T-5.5)/2.));xy=axy+normal*(blend*spec['offset'])[:,None]
  else:xy=axy*(1-blend[:,None])+bxy*blend[:,None]
  xy+=(ego.rear_axle.point.array-axy[0])[None]*(1-smooth(T/3))[:,None]
  raws.append(array_from_xy(xy,ego));meta.append({k:v for k,v in spec.items() if k not in ('line','start')})
 if not raws:return generated
 tracked=generator.simulator.simulate_proposals(np.stack(raws),ego)
 keep=[i for i in range(len(raws)) if feasible(tracked[i],raws[i],ego,limit)]
 # Dedup only added candidates; native 15 are retained byte-for-byte.
 chosen=[];known=[x[:,:2] for x in generated['tracked']]
 for i in keep:
  if any(np.linalg.norm(tracked[i,:,:2]-p,axis=-1).mean()<.15 for p in known):continue
  chosen.append(i);known.append(tracked[i,:,:2])
 if chosen:
  generated=dict(generated,raw=np.concatenate([generated['raw'],np.stack(raws)[chosen]]),tracked=np.concatenate([generated['tracked'],tracked[chosen]]),metadata=generated['metadata']+[dict(meta[i],candidate_id=f'lattice_{i}',source='reachable_lattice',topology=meta[i]['kind']) for i in chosen])
 generated['lattice_attempted']=len(raws);generated['lattice_kept']=len(chosen);generated['speed_limit']=limit
 return generated

def warp_reference(state,scale,ego,start_idx=0):
 # Time warp has zero derivative change at its start; extrapolate only with terminal velocity.
 n=len(state);t=np.arange(n)*.1;h=t[-1];tau=t+(scale-1)*t*smooth(t/max(h,.1))
 xy=np.stack([np.interp(tau,t,state[:,d]) for d in (0,1)],-1)
 over=np.maximum(tau-h,0);xy+=over[:,None]*state[-1,3:5]
 return xy

def refinements(generator,pool,ids,ego):
 raw=[];meta=[];limit=pool.get('speed_limit',float(generator.base._get_starting_lane(ego).speed_limit_mps or 15.))
 for idx in ids:
  for scale in (.9,1.1):
   r=array_from_xy(warp_reference(pool['tracked'][idx],scale,ego),ego);raw.append(r);meta.append(dict(candidate_id=f'refine_{idx}_{scale}',source='bounded_refinement',topology=pool['metadata'][idx].get('topology','route'),parent=int(idx),scale=scale))
 if not raw:return None
 raw=np.stack(raw);tracked=generator.simulator.simulate_proposals(raw,ego);keep=list(range(len(raw))) # Shared final feasibility applies to every family.
 if not keep:return None
 return dict(raw=raw[keep],tracked=tracked[keep],metadata=[meta[i] for i in keep])

def contingencies(pool,ids,ego):
 raw=[];tracked=[];meta=[];prefix=15
 suffix_sim=PDMSimulator(TrajectorySampling(num_poses=65,interval_length=.1))
 for idx in ids:
  root=pool['tracked'][idx];time=TimePoint(ego.time_point.time_us+1500000)
  state=state_array_to_ego_states(root[prefix:prefix+1],[time],ego.car_footprint.vehicle_parameters)[0]
  for scale in (.7,1.15):
   xy=warp_reference(root[prefix:],scale,state);r=np.zeros((66,11));r[:,:2]=xy;r[:,2]=np.arctan2(np.gradient(xy,axis=0)[:,1],np.gradient(xy,axis=0)[:,0]);r[:,3:5]=np.gradient(xy,.1,axis=0);r[:,5:7]=np.gradient(r[:,3:5],.1,axis=0);r[0]=root[prefix]
   suffix=suffix_sim.simulate_proposals(r[None],state)[0];a=np.concatenate([root[:prefix+1],suffix[1:]])
   assert np.array_equal(a[:prefix+1],root[:prefix+1])
   if not np.isfinite(a).all() or np.linalg.norm(a[2:,5:7],axis=-1).max()>4.5:continue
   raw.append(np.concatenate([root[:prefix+1],r[1:]]));tracked.append(a);meta.append(dict(candidate_id=f'branch_{idx}_{scale}',source='contingency',topology=pool['metadata'][idx].get('topology','route'),parent=int(idx),prefix_steps=prefix,scale=scale))
 if not raw:return None
 return dict(raw=np.stack(raw),tracked=np.stack(tracked),metadata=meta)

def append(pool,extra):
 if extra is None:return pool
 return dict(pool,raw=np.concatenate([pool['raw'],extra['raw']]),tracked=np.concatenate([pool['tracked'],extra['tracked']]),metadata=pool['metadata']+extra['metadata'])
