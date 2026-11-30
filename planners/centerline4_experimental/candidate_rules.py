"""Shared 8s raw/rollout rules; no future traffic-light oracle."""
import numpy as np
import shapely
from fixed_checks import feasibility,lane_relation
from lane_constraints import outside_area
from src.planners.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
from traffic_relevance import entry_mask
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from shapely.geometry import Point,LineString

def signal_entries(planner,states,ego):
 n=len(states);bad=np.zeros(n,bool);records=[];vp=ego.car_footprint.vehicle_parameters
 h=states[:,:,2];front=states[:,:,:2]+vp.front_length*np.stack([np.cos(h),np.sin(h)],-1)
 for light in getattr(planner,'current_lights',[]):
  if light.status.name=='GREEN':continue
  cid=str(light.lane_connector_id);co=planner._map_api.get_map_object(cid,SemanticMapLayer.LANE_CONNECTOR)
  if co is None:continue
  ps=co.baseline_path.discrete_path
  if len(ps)<2:continue
  entry=np.array([ps[0].x,ps[0].y]);tan=np.array([np.cos(ps[0].heading),np.sin(ps[0].heading)]);normal=np.array([-tan[1],tan[0]])
  width=co.polygon.intersection(LineString([entry-10*normal,entry+10*normal])).length;half=float(np.clip(width/2,1.5,3.5)) if width>1 else 2.5
  inside=np.array([co.polygon.covers(Point(x)) for x in front[:,0]])
  cross=entry_mask(front,h,entry,tan,half,np.zeros(n,bool),inside,float(ego.dynamic_car_state.speed))
  bad|=cross;records.append(dict(connector=cid,status=light.status.name,crossings=int(cross.sum())))
 return bad,records

def _full_check(planner,pool,ego):
 phys,pa=feasibility(planner,pool,ego);raw=pool['raw'];tracked=pool['tracked'];c=planner.turn_corridor;vp=ego.car_footprint.vehicle_parameters
 result=phys.copy();detail={'physical':pa}
 for name,a in [('raw',raw),('tracked',tracked)]:
  lane,la=c.check(a,ego)
  mid=(a[:,1:]+a[:,:-1])/2;mid[:,:,2]=a[:,:-1,2]+.5*np.arctan2(np.sin(a[:,1:,2]-a[:,:-1,2]),np.cos(a[:,1:,2]-a[:,:-1,2]))
  dense=np.concatenate([a,mid],axis=1)
  bodies=shapely.polygons(state_array_to_coords_array(dense,vp)[:,:,:4,:])
  footprint=(outside_area(bodies,c.drivable)<=1e-6).all(1)
  # Reference speed is derived from positions, not native PDM's zero derivative fields.
  speed=np.linalg.norm(np.diff(a[:,:,:2],axis=1),axis=-1)/.1 if name=='raw' else np.linalg.norm(a[:,1:,3:5],axis=-1)
  h=a[:,1:,2];center=a[:,1:,:2]+vp.rear_axle_to_center*np.stack([np.cos(h),np.sin(h)],-1)
  fallback=float(planner.route._get_starting_lane(ego).speed_limit_mps or 15.)
  _,cap,_=lane_relation(center,h,planner.route._drivable_area_map,planner._map_api,fallback)
  inherited=np.maximum(float(ego.dynamic_car_state.speed)-1.5*np.arange(1,81)*.1,0)
  speed_ok=(speed<=np.maximum(cap,inherited[None])+1e-5).all(1)
  # Vehicle CENTER follows the route centerline. Initial localization offset may recover over 5m.
  allcenter=a[:,:,:2]+vp.rear_axle_to_center*np.stack([np.cos(a[:,:,2]),np.sin(a[:,:,2])],-1)
  ss=shapely.line_locate_point(c.line,shapely.points(allcenter.reshape(-1,2))).reshape(len(a),81)
  offset=shapely.distance(shapely.points(allcenter.reshape(-1,2)),c.line).reshape(len(a),81)
  fade=np.maximum(0,1-np.maximum.accumulate(np.maximum(ss-ss[:,0,None],0),axis=1)/5.)
  tolerance=.65 if name=='raw' else 1.25
  centered=(offset<=tolerance+np.maximum(offset[:,0,None]-tolerance,0)*fade+1e-5).all(1)
  red,signals=signal_entries(planner,a,ego)
  result &= lane&footprint&speed_ok&centered&~red
  detail[name]=dict(lane=la,absolute_footprint_rejected=int((~footprint).sum()),speed_rejected=int((~speed_ok).sum()),centerline_rejected=int((~centered).sum()),non_green_crossing_rejected=int(red.sum()),signals=signals)
 detail.update(total=len(result),accepted=int(result.sum()),horizon_s=8.,raw_and_tracked=True,speed_tolerance_mps=0.,centerline_tolerance_m=.65)
 return result,detail



def check(planner,pool,ego):
 # Algebraically identical admission: physically invalid candidates can never pass.
 phys,pa=feasibility(planner,pool,ego);valid=np.zeros(len(phys),bool);ids=np.flatnonzero(phys)
 if len(ids):
  small=dict(raw=pool['raw'][ids],tracked=pool['tracked'][ids]);accepted,audit=_full_check(planner,small,ego);valid[ids]=accepted
 else:audit=dict(raw={},tracked={},horizon_s=8.,raw_and_tracked=True,speed_tolerance_mps=0.,centerline_tolerance_m=.65)
 audit.update(physical=pa,total=len(phys),accepted=int(valid.sum()),geometry_checked=len(ids),geometry_scope='physically feasible candidates; invalid dynamics rejected before geometry')
 return valid,audit
