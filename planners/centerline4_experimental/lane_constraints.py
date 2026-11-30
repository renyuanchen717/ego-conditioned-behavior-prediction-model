"""Connected-lane routing is distinct from full-body drivable-surface support."""
import json
import numpy as np
import shapely
from shapely.geometry import Point,LineString,Polygon
from shapely.ops import unary_union
from src.planners.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array

def repair_small_holes(geom,max_area=.25):
 parts=list(geom.geoms) if hasattr(geom,'geoms') else [geom];filled=[];result=[]
 for p in parts:
  holes=[]
  for h in p.interiors:
   a=Polygon(h).area
   if a<=max_area:filled.append(float(a))
   else:holes.append(h.coords)
  result.append(Polygon(p.exterior.coords,holes))
 return unary_union(result),filled

def outside_area(body,road):
 covered=shapely.covers(road,body);out=np.zeros(covered.shape)
 if (~covered).any():out[~covered]=shapely.area(shapely.difference(body[~covered],road))
 return out

class TurnCorridor:
 def __init__(self,planner,ego):
  base=planner.route;start=base._get_starting_lane(ego);self.line=LineString([[p.x,p.y] for p in base._centerline.discrete_path]);seq=[start]
  for _ in range(40):
   choices=[e for e in seq[-1].outgoing_edges if e.id not in {x.id for x in seq}]
   if not choices:break
   def error(e):
    ps=e.baseline_path.discrete_path
    return np.mean([self.line.distance(Point(p.x,p.y)) for p in ps[::max(1,len(ps)//10)]])
   nxt=min(choices,key=error)
   if error(nxt)>2.:break
   seq.append(nxt)
   if sum(e.baseline_path.linestring.length for e in seq)>220:break
  before=list(start.incoming_edges)
  if before:before=[min(before,key=lambda e:abs(np.arctan2(np.sin(e.baseline_path.discrete_path[-1].heading-ego.rear_axle.heading),np.cos(e.baseline_path.discrete_path[-1].heading-ego.rear_axle.heading))))]
  self.road=unary_union([e.polygon for e in before+seq]).buffer(.10)
  raw=unary_union(base._drivable_area_map._geometries).buffer(.10)
  self.drivable,self.filled_holes=repair_small_holes(raw)
  shapely.prepare(self.drivable);shapely.prepare(self.road)
  self.ids=[str(e.id) for e in seq]
  info=dict(lane_ids=self.ids,incoming_ids=[str(e.id) for e in before],reference='fixed connected official PDM route',map_tolerance_m=.10,filled_holes_m2=self.filled_holes,max_enclosed_hole_area_m2=.25,body_surface='full drivable surface, not individual lane polygon',nominal_rear_offset_m=1.25,heading_deg=25,centerline=list(self.line.coords),polygons=[list(p.exterior.coords) for p in (self.road.geoms if hasattr(self.road,'geoms') else [self.road])])
  (planner.audit_dir/'lane_corridor.json').write_text(json.dumps(info,indent=2))
 def reference(self,progress):
  progress=np.asarray(progress);p=shapely.get_coordinates(shapely.line_interpolate_point(self.line,progress))
  a=shapely.get_coordinates(shapely.line_interpolate_point(self.line,np.maximum(0,progress-.2)));b=shapely.get_coordinates(shapely.line_interpolate_point(self.line,np.minimum(self.line.length,progress+.2)))
  return p,np.arctan2(b[:,1]-a[:,1],b[:,0]-a[:,0])
 def check(self,states,ego):
  # 0.05s checks include intermediate footprints; not a continuous-time certificate.
  mid=(states[:,1:]+states[:,:-1])/2;mid[:,:,2]=states[:,:-1,2]+.5*np.arctan2(np.sin(states[:,1:,2]-states[:,:-1,2]),np.cos(states[:,1:,2]-states[:,:-1,2]))
  a=np.empty((len(states),2*states.shape[1]-1,states.shape[2]));a[:,::2]=states;a[:,1::2]=mid
  n,t=a.shape[:2];xy=a[:,:,:2];ss=shapely.line_locate_point(self.line,shapely.points(xy.reshape(-1,2))).reshape(n,t)
  ref,hh=self.reference(ss.ravel());ref=ref.reshape(n,t,2);hh=hh.reshape(n,t)
  off=np.linalg.norm(xy-ref,axis=-1);angle=np.abs(np.arctan2(np.sin(a[:,:,2]-hh),np.cos(a[:,:,2]-hh)))
  corners=state_array_to_coords_array(a,ego.car_footprint.vehicle_parameters)[:,:,:4,:];body=shapely.polygons(corners);outside=outside_area(body,self.drivable)
  travel=np.maximum.accumulate(np.maximum(ss-ss[:,0,None],0),axis=1);fade=np.maximum(0,1-travel/5.)
  center=xy+ego.car_footprint.vehicle_parameters.rear_axle_to_center*np.stack([np.cos(a[:,:,2]),np.sin(a[:,:,2])],-1)
  lane_dist=shapely.distance(shapely.points(center.reshape(-1,2)),self.road).reshape(n,t)
  lane_ok=(lane_dist<=lane_dist[:,0,None]*fade+.01).all(1)
  lateral=(off<=1.25+np.maximum(off[:,0,None]-1.25,0)*fade+1e-6).all(1)
  direction=(angle<=np.deg2rad(25)+np.maximum(angle[:,0,None]-np.deg2rad(25),0)*fade+1e-6).all(1)
  area=(outside<=outside[:,0,None]*fade+1e-6).all(1);forward=(np.diff(ss,axis=1)>=-.10).all(1)
  ok=lane_ok&lateral&direction&area&forward
  return ok,dict(total=n,passed=int(ok.sum()),rejected_lane_center=int((~lane_ok).sum()),rejected_offset=int((~lateral).sum()),rejected_heading=int((~direction).sum()),rejected_footprint=int((~area).sum()),rejected_reverse=int((~forward).sum()),initial_outside_m2=float(outside[:,0].max()),max_outside_m2=float(outside.max()),max_offset_m=float(off.max()),lane_ids=self.ids,footprint_sample_dt_s=.05)
