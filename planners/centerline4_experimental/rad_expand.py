"""Lane-centerline anchored spatial paths with native/vocabulary longitudinal diversity."""
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Point,LineString
from scipy.interpolate import CubicHermiteSpline
from candidates import append,smooth

class Expansion:
 def __init__(self,init,use_vocabulary):
  self.v=np.load(Path(__file__).parent.parent/'vocabulary/vocabulary.npz')['trajectories'] if use_vocabulary else np.empty((0,81,3))
  self.paths=None
 def spatial_paths(self,planner,ego):
  if self.paths is not None:return self.paths,self.path_audit
  c=planner.turn_corridor;vp=ego.car_footprint.vehicle_parameters;center=ego.center.point.array;u=c.line.project(Point(center));length=min(70.,c.line.length-u-2)
  if length<3:return [],[]
  knots=np.linspace(0,length,max(7,int(length/.5)+1));ref,h=c.reference(u+knots);initial=center-ref[0];paths=[];audit=[]
  from itertools import product
  from lane_constraints import outside_area
  from src.planners.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
  normal=np.stack([-np.sin(h),np.cos(h)],-1)
  for recovery,offset in product((3.,5.,8.),(-.3,-.15,0.,.15,.3)):
   xy=ref+normal*(offset*smooth(knots/6))[:,None]+initial[None]*(1-smooth(knots/recovery))[:,None];d=np.gradient(xy,knots,axis=0);d[0]=[np.cos(ego.rear_axle.heading),np.sin(ego.rear_axle.heading)]
   spline=CubicHermiteSpline(knots,xy,d);s=np.linspace(0,length,int(length/.025)+1);cent=spline(s);tangent=spline(s,1)
   # Kinematic rear-axle path whose body center tracks the centerline-guided curve.
   yaw=np.empty(len(s));yaw[0]=ego.rear_axle.heading;L=vp.rear_axle_to_center
   for k in range(1,len(s)):
    ds=s[k]-s[k-1];v=(tangent[k]+tangent[k-1])/2;f=lambda q:(-np.sin(q)*v[0]+np.cos(q)*v[1])/L
    q=yaw[k-1];k1=f(q);k2=f(q+.5*ds*k1);k3=f(q+.5*ds*k2);k4=f(q+ds*k3);yaw[k]=q+ds*(k1+2*k2+2*k3+k4)/6
   rear=cent-L*np.stack([np.cos(yaw),np.sin(yaw)],-1);line=LineString(rear)
   if any(line.hausdorff_distance(p['line'])<.05 for p in paths):continue
   a=np.zeros((1,len(s),11));a[0,:,:2]=rear;a[0,:,2]=yaw
   body=shapely.polygons(state_array_to_coords_array(a,vp)[:,:,:4,:]);outside=outside_area(body,c.drivable)
   cost=(float(outside.max()),float(outside.mean()),abs(offset),recovery)
   paths.append(dict(line=line,offset=offset,recovery=recovery,cost=cost,xy=rear.tolist()))
   audit.append(dict(offset_m=offset,max_footprint_outside_m2=float(outside.max()),recovery_m=recovery,anchor='initial scene state, not reset during replanning',body_center_reference='connected lane centerline',length_m=line.length))
  paths=sorted(paths,key=lambda p:p['cost'])[:3]
  self.paths=paths;self.path_audit=audit
  import json
  (planner.audit_dir/'anchored_centerline_paths.json').write_text(json.dumps(dict(paths=[{k:v for k,v in p.items() if k!='line'} for p in paths],audit=audit),indent=2))
  return paths,audit
 def expand(self,planner,pool,ego,obs,lights):
  paths,path_audit=self.spatial_paths(planner,ego);raw=[];meta=[];t=np.arange(81)*.1;v0=max(0,float(ego.dynamic_car_state.speed))
  profiles=[(f'native_{i}',np.r_[0,np.cumsum(np.linalg.norm(np.diff(pool['raw'][i,:,:2],axis=0),axis=-1))],False) for i in range(15)]
  profiles += [(f'vocab_{i:04d}',np.r_[0,np.cumsum(np.linalg.norm(np.diff(v[:,:2],axis=0),axis=-1))],False) for i,v in enumerate(self.v)]
  for decel in (1.,2.,3.5,4.):
   vel=np.maximum(v0-decel*t,0);dist=np.r_[0,np.cumsum((vel[:-1]+vel[1:])*.05)];profiles.append((f'brake_{decel}',dist,True))
  for j,p in enumerate(paths):
   line=p['line'];start=line.project(Point(ego.rear_axle.x,ego.rear_axle.y));remaining=line.length-start-.2
   limit=max(.1,float(planner.route._get_starting_lane(ego).speed_limit_mps or 15.)-.08)
   for name,dist,brake in profiles:
    # Clip speed while retaining the temporal shape and distinct vocabulary profiles.
    vel=np.minimum(np.maximum(np.diff(dist)/.1,0),limit);dist=np.r_[0,np.cumsum(vel*.1)]
    if dist[-1]>remaining:continue
    pos=start+dist;xy=shapely.get_coordinates(shapely.line_interpolate_point(line,pos));lo=shapely.get_coordinates(shapely.line_interpolate_point(line,np.maximum(pos-.05,0)));hi=shapely.get_coordinates(shapely.line_interpolate_point(line,np.minimum(pos+.05,line.length)));heading=np.unwrap(np.arctan2(hi[:,1]-lo[:,1],hi[:,0]-lo[:,0]))
    r=np.zeros((81,11));r[:,:2]=xy;r[:,2]=heading;r[:,3:5]=np.gradient(xy,.1,axis=0);r[:,5:7]=np.gradient(r[:,3:5],.1,axis=0);r[:,9]=np.gradient(heading,.1);r[:,10]=np.gradient(r[:,9],.1)
    raw.append(r);meta.append(dict(candidate_id=f'centerline{j}_{name}',source='anchored_lane_centerline',offset_m=p['offset'],recovery_m=p['recovery'],lane_ids=planner.turn_corridor.ids,emergency_candidate=brake))
  if not raw:return pool,dict(accepted=0,path_search=path_audit)
  raw=np.stack(raw);tracked=planner.generator.simulator.simulate_proposals(raw,ego);extra=dict(raw=raw,tracked=tracked,metadata=meta)
  from candidate_rules import check
  valid,audit=check(planner,extra,ego);keep=[];known=[x[:,:2] for x in pool['tracked']]
  for i in np.flatnonzero(valid):
   if not meta[i]['emergency_candidate'] and any(np.linalg.norm(tracked[i,:,:2]-x,axis=-1).mean()<.15 for x in known):continue
   keep.append(int(i));known.append(tracked[i,:,:2])
  if planner.iteration==0:
   np.savez_compressed(planner.audit_dir/'centerline_candidates.npz',raw=raw,tracked=tracked,accepted=valid)
  if keep:pool=append(pool,dict(raw=raw[keep],tracked=tracked[keep],metadata=[meta[i] for i in keep]))
  return pool,dict(proposed=len(raw),accepted=len(keep),spatial_paths=len(paths),rules=audit,path_search=path_audit,vocabulary_profiles=len(self.v),valid_brake_candidates=sum(meta[i]['emergency_candidate'] for i in keep))
