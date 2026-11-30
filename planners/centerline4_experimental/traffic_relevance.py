"""Candidate-specific RED entry relevance, using current signals only.
Existing PDM red occupancy remains unchanged. No red signal is relaxed here.
"""
import numpy as np
from shapely.geometry import Point

def entry_mask(front,heading,entry,tangent,half_width,incoming,start_inside,speed):
 delta=front-entry
 along=delta@tangent
 side=np.abs(delta@np.array([-tangent[1],tangent[0]]))
 alignment=np.cos(heading-np.arctan2(tangent[1],tangent[0]))>.5
 crossing=(along[:,:-1]<=0)&(along[:,1:]>0)&(side[:,1:]<=half_width)&alignment[:,1:]
 entry=crossing.any(1)&~start_inside
 # Waiting in the incoming lane near its stop line is still RED-relevant.
 waiting=incoming&(along[:,0]<=0)&(along[:,0]>=-max(5.,speed*speed/4.+2.))&(side[:,0]<=half_width)&alignment[:,0]&~start_inside
 return entry|waiting

def relevant_red(planner,states,ego):
 n=len(states);mask=np.zeros(n,dtype=bool);audit=[]
 from nuplan.common.maps.maps_datatypes import SemanticMapLayer
 vp=ego.car_footprint.vehicle_parameters
 heading=states[:,:41,2];front=states[:,:41,:2]+(vp.rear_axle_to_center+vp.length/2)*np.stack([np.cos(heading),np.sin(heading)],-1)
 api=planner.route._map_api
 for light in planner.current_lights:
  if light.status.name!='RED':continue
  cid=str(light.lane_connector_id)
  if cid not in planner.route._route_lane_dict:continue
  connector=api.get_map_object(cid,SemanticMapLayer.LANE_CONNECTOR)
  if connector is None:continue
  path=connector.baseline_path.discrete_path
  if len(path)<2:continue
  entry=np.array([path[0].x,path[0].y]);tangent=np.array([np.cos(path[0].heading),np.sin(path[0].heading)])
  # Estimate entry half-width from the nearest incoming lane, bounded for map artifacts.
  incoming_edges=connector.incoming_edges
  half_width=2.5
  if incoming_edges:
   normal=np.array([-tangent[1],tangent[0]])
   from shapely.geometry import LineString
   cross=LineString([entry-10*normal,entry+10*normal])
   width=connector.polygon.intersection(cross).length
   if width>1:half_width=float(np.clip(width/2,1.5,3.5))
  inside=np.array([connector.polygon.contains(Point(p)) for p in front[:,0]])
  incoming=np.array([any(e.polygon.covers(Point(p)) for e in incoming_edges) for p in states[:,0,:2]])
  relevant=entry_mask(front,heading,entry,tangent,half_width,incoming,inside,float(ego.dynamic_car_state.speed))
  mask|=relevant
  audit.append(dict(connector=cid,relevant_candidates=int(relevant.sum()),already_inside_candidates=int(inside.sum()),entry_half_width_m=half_width))
 return mask,audit
