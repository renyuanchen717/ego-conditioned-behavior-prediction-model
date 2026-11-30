"""Shared feasibility, map geometry and deterministic native tie preference."""
import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import unary_union
from shapely.strtree import STRtree
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
from src.planners.pdm_planner.scoring.pdm_scorer import PDMScorer
from src.planners.pdm_planner.utils.pdm_enums import EgoAreaIndex
EPS=1e-4
TOL=0.

def native_argmax(scores,eligible=None):
 scores=np.asarray(scores);ids=np.flatnonzero(np.ones(len(scores),bool) if eligible is None else eligible)
 if not len(ids):return int(np.argmax(scores))
 best=ids[np.argmax(scores[ids])];native=ids[(ids<15)&(scores[ids]>=scores[best]-EPS)]
 return int(native[np.argmax(scores[native])]) if len(native) else int(best)

_EDGE_CACHE={}
def lane_data(area,api):
 if hasattr(area,'_fixed_data'):return area._fixed_data
 polygons=[];lines=[];limits=[]
 for token in area.tokens:
  key=(api.map_name,token)
  if key not in _EDGE_CACHE:
   edge=None
   for layer in (L.LANE,L.LANE_CONNECTOR):
    try:edge=api.get_map_object(token,layer)
    except (KeyError,ValueError,AssertionError):edge=None
    if edge is not None:break
   _EDGE_CACHE[key]=edge
  edge=_EDGE_CACHE[key]
  if edge is None:continue
  line=LineString([(p.x,p.y) for p in edge.baseline_path.discrete_path])
  if line.length<=1e-6:continue
  polygons.append(edge.polygon.buffer(TOL));lines.append(line);limits.append(float(edge.speed_limit_mps or np.nan))
 area._fixed_data=(STRtree(polygons),np.asarray(lines,dtype=object),np.asarray(limits),unary_union(area._geometries).buffer(TOL))
 return area._fixed_data

def lane_relation(xy,yaw,area,api,fallback_limit):
 tree,lines,limits,union=lane_data(area,api);pts=shapely.points(np.asarray(xy).reshape(-1,2));angles=np.asarray(yaw).reshape(-1)
 best=np.full(len(pts),np.inf);cap=np.full(len(pts),float(fallback_limit));pairs=tree.query(pts,predicate='covered_by')
 if pairs.size:
  pi,li=pairs;dist=shapely.line_locate_point(lines[li],pts[pi]);before=shapely.line_interpolate_point(lines[li],np.maximum(dist-.2,0));after=shapely.line_interpolate_point(lines[li],np.minimum(dist+.2,shapely.length(lines[li])))
  delta=shapely.get_coordinates(after)-shapely.get_coordinates(before);head=np.arctan2(delta[:,1],delta[:,0]);error=np.abs(np.arctan2(np.sin(angles[pi]-head),np.cos(angles[pi]-head)))
  # At overlapping connectors, use the lane most aligned with the vehicle.
  order=np.lexsort((li,error,pi));p=pi[order];first=np.r_[True,p[1:]!=p[:-1]];take=order[first];best[pi[take]]=error[take]
  valid=np.isfinite(limits[li[take]])&(limits[li[take]]>0);cap[pi[take][valid]]=limits[li[take][valid]]
 return (np.isfinite(best)&(best>np.pi/2)).reshape(np.shape(yaw)),cap.reshape(np.shape(yaw)),~np.isfinite(best)

_original_area=PDMScorer._calculate_ego_area
def fixed_area(self):
 _original_area(self)
 _,_,_,road=lane_data(self._drivable_area_map,self._map_api)
 corners=self._ego_coords[:,:,:4,:];inside=shapely.covers(road,shapely.points(corners.reshape(-1,2))).reshape(corners.shape[:-1])
 self._ego_areas[:,:,EgoAreaIndex.NON_DRIVABLE_AREA]=~inside.all(-1)
 reverse,_,_=lane_relation(self._ego_coords[:,:,-1,:],self._states[:,:,2],self._drivable_area_map,self._map_api,15.)
 self._ego_areas[:,:,EgoAreaIndex.ONCOMING_TRAFFIC]=reverse
PDMScorer._calculate_ego_area=fixed_area

def dynamics_mask(tracked,raw,limits,initial_speed):
 speed=np.linalg.norm(tracked[:,:,3:5],axis=-1);t=np.arange(tracked.shape[1])*.1
 cap=np.maximum(limits,np.maximum(float(initial_speed)-1.5*t,0)[None,:])
 reasons=dict(nonfinite=~np.isfinite(tracked).all((1,2))|~np.isfinite(raw).all((1,2)),speed=(speed>cap+1e-6).any(1),acceleration=(np.linalg.norm(tracked[:,2:,5:7],axis=-1)>4.5).any(1),lateral_acceleration=(speed[:,2:]*np.abs(tracked[:,2:,9])>4.).any(1),tracking=(np.linalg.norm(tracked[:,:,:2]-raw[:,:,:2],axis=-1)>3.).any(1))
 return ~np.stack(list(reasons.values())).any(0),reasons

def feasibility(planner,pool,ego):
 a=pool['tracked'];raw=pool['raw'];vp=ego.car_footprint.vehicle_parameters;xy=a[:,:,:2]+vp.rear_axle_to_center*np.stack([np.cos(a[:,:,2]),np.sin(a[:,:,2])],-1)
 fallback=float(planner.route._get_starting_lane(ego).speed_limit_mps or 15.)
 _,limits,unknown=lane_relation(xy,a[:,:,2],planner.route._drivable_area_map,planner._map_api,fallback)
 good,reasons=dynamics_mask(a,raw,limits,ego.dynamic_car_state.speed)
 # Geometry and direction are scoring terms, never candidate-admission gates.
 # Existing speed/physical checks remain unchanged.
 return good,dict(total=len(a),feasible=int(good.sum()),rejected={k:int(v.sum()) for k,v in reasons.items()},speed_limit_fallback_points=int(unknown.sum()),speed_limit_min_mps=float(limits.min()),speed_limit_max_mps=float(limits.max()))
