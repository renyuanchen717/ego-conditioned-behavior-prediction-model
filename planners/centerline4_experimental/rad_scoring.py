"""Paper-based RAD-style scoring. Numerical relaxation rules are explicit assumptions."""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.ops import unary_union
from src.planners.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array,ego_states_to_state_array
from fixed_checks import feasibility,native_argmax
CFG=json.loads((Path(__file__).parent/'relaxation_config.json').read_text())

def geometry_values(planner,states,ego):
 area=planner.route._drivable_area_map
 if not hasattr(area,'_rad_road'):area._rad_road=unary_union(area._geometries)
 road=planner.turn_corridor.drivable if hasattr(planner,'turn_corridor') else area._rad_road
 coords=state_array_to_coords_array(states,ego.car_footprint.vehicle_parameters)[:,:,:4,:]
 polygons=shapely.polygons(coords)
 inside=shapely.covers(road,polygons)
 corner_dist=shapely.distance(shapely.points(coords.reshape(-1,2)),road).reshape(coords.shape[:-1])
 depth=corner_dist.max(-1)
 return inside,depth

def score_arrays(mm,ww,progress,physical,area_compliance,depth,goal_gain,relax):
 # PDM's implemented quality weights (progress=5,TTC=5,comfort=2) retained.
 col=mm[0];direction=mm[2];area=area_compliance.astype(float)
 if np.any(relax):
  floor=CFG['relaxed_area_factor']
  area=np.where(relax,np.where(area>0,1.,floor*np.exp(-depth.mean(1)/CFG['outside_depth_scale_m'])),area)
  direction=np.where(relax,CFG['relaxed_direction_floor']+(1-CFG['relaxed_direction_floor'])*direction,direction)
 mult=col*area*direction*physical
 raw=np.maximum(progress,0)*mult
 norm=raw/raw.max() if raw.max()>.1 else (mult>0).astype(float)
 quality=(5*norm+5*ww[1]+2*ww[2])/12
 # Higher-is-better convention: reward distance-to-goal reduction, not distance.
 score=mult*(quality+CFG['goal_weight']*np.clip(goal_gain/CFG['goal_scale_m'],-1,1))
 return score

def select_pool(planner,pool,ego):
 mm=np.stack([x['mm'][:,0] for x in planner.cache],1)
 ww=np.stack([x['ww'][:,0] for x in planner.cache],1)
 progress=np.array([x['pp'][0] for x in planner.cache]);ct=np.stack([x['collision'] for x in planner.cache]);tt=np.stack([x['ttc'] for x in planner.cache])
 from candidate_rules import check as check_rules
 physical,check=check_rules(planner,pool,ego)
 inside,depth=geometry_values(planner,pool['tracked'],ego)
 area=inside[:,:41].all(1);depth4=depth[:,:41];direction=mm[2]
 goal_dist=np.linalg.norm(planner.mission_goal-ego.rear_axle.point.array)
 gain=goal_dist-np.linalg.norm(pool['tracked'][:,40,:2]-planner.mission_goal,axis=-1)
 nominal=physical&area&(direction>0)&(ct.min(1)>2)&(tt.min(1)>2)
 moving=physical&(progress>CFG['moving_progress_m'])&(ct.min(1)>2)&(tt.min(1)>2)
 geometry_block=bool(moving.any() and not (nominal&moving).any())
 hist=planner.rad_position_history;stuck=False
 if len(hist)>1:
  old=[x for x in hist if hist[-1][0]-x[0]>=CFG['stuck_window_s']]
  if old:stuck=bool(np.linalg.norm(hist[-1][1]-old[-1][1])<CFG['stuck_distance_m'] and goal_dist>10)
 # Restrict inhibition to the candidate's forward entry into a RED connector.
 from traffic_relevance import relevant_red
 red,signal_audit=relevant_red(planner,pool['tracked'],ego)
 initial_outside=bool(not inside[0,0]);relax=(geometry_block or stuck or initial_outside)&~red
 utility=score_arrays(mm,ww,progress,physical,area,depth4,gain,relax)
 eligible=physical.copy() # Geometry is evaluated in the score, not admission.
 selected=native_argmax(utility,eligible)
 audit=dict(relaxation_active=bool(relax.any()),relaxed_candidate_count=int(relax.sum()),traffic_light_relevance=signal_audit,geometry_block=geometry_block,stuck=stuck,initial_footprint_outside=initial_outside,red_light_inhibits=bool(red.any()),red_inhibited_candidates=int(red.sum()),nominal_candidate_count=int(nominal.sum()),physical_candidate_count=int(physical.sum()),full8_inside_count=int(inside.all(1).sum()),area4_inside_count=int(area.sum()),selected_outside4_max_m=float(depth4[selected].max()),selected_outside8_max_m=float(depth[selected].max()),selected_goal_gain_m=float(gain[selected]),config=CFG)
 return selected,dict(scores=utility[:,None],utility=utility,collision=ct,ttc=tt,geometry=area&(direction>0),eligible=eligible,feasible=physical,relaxation_mask=relax,feasibility_audit=check,rad_audit=audit)

def audit_execution(planner,trajectory,ego):
 a=ego_states_to_state_array(trajectory.get_sampled_trajectory())
 inside,depth=geometry_values(planner,a[None],ego)
 return dict(mode='audit_only_no_geometry_abort',horizon_s=(len(a)-1)*.1,all_footprints_inside=bool(inside.all()),max_corner_outside_m=float(depth.max()),outside_sample_count=int((~inside).sum()))
