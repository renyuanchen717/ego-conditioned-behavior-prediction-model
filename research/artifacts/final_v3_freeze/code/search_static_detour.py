"""Bounded offline forward-only curvature-lattice diagnostic on current geometry.

No learned predictions or moving-traffic claims. A solution is only a spatial
candidate; time parametrization, tracking, conditional scoring and closed-loop
evaluation are still required before it can be used as a planner improvement.
"""
import argparse, collections, collections.abc, heapq, io, json, math, os, time
from pathlib import Path
import numpy as np
collections.Generator = collections.abc.Generator
np.bool = np.bool_
import bootstrap, torch
torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
import shapely
from shapely.geometry import Point, Polygon
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('scenario',type=Path);p.add_argument('--step',type=int,default=0);p.add_argument('--max-expansions',type=int,default=20000);p.add_argument('--goal-on-route',action='store_true');p.add_argument('--clearance',type=float,default=0.);a=p.parse_args()
log=SimulationLog.load_data(next(a.scenario.glob('simulation_log/**/*.msgpack.xz')))
c=json.loads((a.scenario.parent/'config.json').read_text());c['prediction']='cv'
config=bootstrap.OUTPUT/'config.json';config.write_text(json.dumps(c));os.environ['RESEARCH_CONFIG']=str(config)
planner=ResearchPlanner();planner.initialize(log.planner.init)
for sample in log.simulation_history.data[:a.step+1]:planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
ego=sample.ego_state;vp=ego.car_footprint.vehicle_parameters
path=planner.base._centerline;line=path.linestring
start_station=line.project(Point(*ego.rear_axle.point.array));goal_station=min(start_station+50,path.length-1)
goal=path.interpolate(np.array([goal_station]),as_array=True)[0]
road=shapely.union_all(planner.base._drivable_area_map._geometries)
static=[o for o in sample.observation.tracked_objects if o.tracked_object_type.name in ('TRAFFIC_CONE','BARRIER','GENERIC_OBJECT') or (o.tracked_object_type.name=='VEHICLE' and np.hypot(o.velocity.x,o.velocity.y)<.5)]
obstacles=shapely.union_all([o.box.geometry for o in static]);shapely.prepare(road);shapely.prepare(obstacles)
local=np.array([[vp.rear_axle_to_center+vp.length/2,vp.width/2],[vp.rear_axle_to_center+vp.length/2,-vp.width/2],[vp.rear_axle_to_center-vp.length/2,-vp.width/2],[vp.rear_axle_to_center-vp.length/2,vp.width/2]])
origin=ego.rear_axle.point.array
def footprint(pose):
    x,y,h=pose;c,s=np.cos(h),np.sin(h)
    return Polygon(local@np.array([[c,s],[-s,c]])+np.array([x,y]))
def key(pose):
    return (round((pose[0]-origin[0])/.5),round((pose[1]-origin[1])/.5),round((pose[2]%(2*np.pi))/(np.pi/18))%36)
def advance(pose,k,distance):
    x,y,h=pose
    if abs(k)<1e-10:return (x+distance*np.cos(h),y+distance*np.sin(h),h)
    return (x+(np.sin(h+k*distance)-np.sin(h))/k,y+(-np.cos(h+k*distance)+np.cos(h))/k,h+k*distance)
def heuristic(pose):return max(0.,float(np.linalg.norm(np.array(pose[:2])-goal[:2]))-9.)
start=tuple(ego.rear_axle.serialize());nodes=[(start,-1,0.)];queue=[(heuristic(start),0)];best={key(start):0.};found=None;closest=0;best_progress=start_station;expansions=0;began=time.perf_counter()
while queue and expansions<a.max_expansions:
    _,index=heapq.heappop(queue);pose,parent,cost=nodes[index]
    if cost>best.get(key(pose),float('inf'))+1e-8:continue
    expansions+=1;station=line.project(Point(*pose[:2]))
    if station>best_progress:best_progress=station;closest=index
    if station>=goal_station-1 and (not a.goal_on_route or np.linalg.norm(np.array(pose[:2])-goal[:2])<1.5) and abs(math.atan2(math.sin(pose[2]-goal[2]),math.cos(pose[2]-goal[2])))<.5:
        found=index;break
    for curvature in (-.2,-.1,0.,.1,.2):
        middle=advance(pose,curvature,.5);end=advance(pose,curvature,1.)
        if np.linalg.norm(np.array(end[:2])-origin)>75:continue
        boxes=[footprint(middle).buffer(a.clearance),footprint(end).buffer(a.clearance)]
        if not all(shapely.covers(road,boxes)) or any(shapely.intersects(obstacles,boxes)):continue
        new_cost=cost+1.+.15*abs(curvature);state_key=key(end)
        if new_cost>=best.get(state_key,float('inf'))-1e-8:continue
        best[state_key]=new_cost;nodes.append((end,index,new_cost));heapq.heappush(queue,(new_cost+heuristic(end),len(nodes)-1))
chosen=found if found is not None else closest;poses=[]
while chosen!=-1:
    pose,parent,_=nodes[chosen];poses.append(pose);chosen=parent
poses=np.array(poses[::-1]);np.save(bootstrap.OUTPUT/'spatial_path.npy',poses)
fig,ax=plt.subplots(figsize=(8,8))
for polygon in planner.base._drivable_area_map._geometries:
    xy=np.array(polygon.exterior.coords)[:,:2]-origin;ax.plot(xy[:,0],xy[:,1],color='.65',lw=.7)
for obj in static:
    xy=np.array(obj.box.geometry.exterior.coords)[:,:2]-origin;ax.fill(xy[:,0],xy[:,1],color='tab:red',alpha=.5)
xy=poses[:,:2]-origin;ax.plot(xy[:,0],xy[:,1],color='tab:blue',lw=2)
for pose in poses[::5]:
    xy=np.array(footprint(pose).exterior.coords)-origin;ax.plot(xy[:,0],xy[:,1],color='tab:blue',alpha=.4)
ax.set_aspect('equal');ax.set(xlim=(-65,65),ylim=(-65,65),title=f'{a.scenario.name}: static lattice '+('solution' if found is not None else 'best partial'),xlabel='World X relative to ego (m)',ylabel='World Y relative to ego (m)');fig.tight_layout();fig.savefig(bootstrap.OUTPUT/'spatial_path.png',dpi=180)
report=dict(source=str(a.scenario.resolve()),step=a.step,found=found is not None,goal_on_route=a.goal_on_route,clearance_m=a.clearance,expansions=expansions,max_expansions=a.max_expansions,elapsed_s=time.perf_counter()-began,furthest_route_progress_m=best_progress-start_station,path_length_m=len(poses)-1,max_curvature_per_m=.2,sampled_collision_spacing_m=.5,scope='Forward spatial lattice, current static obstacles and drivable union only. Goal permits another drivable lane unless goal_on_route is true. No moving traffic, tracking, time parametrization, conditional forecasting, continuous collision guarantee or closed-loop result. Search failure is not proof of impossibility.')
if found is not None:
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
    from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    spatial=PDMPath([StateSE2(*pose) for pose in poses]);references=[]
    speeds=(2.,3.,4.,5.,6.)
    for target_speed in speeds:
        velocity=float(ego.dynamic_car_state.speed);acceleration=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x);progress=[0.]
        for _ in range(250):
            desired=np.clip(target_speed-velocity,-2.,1.);acceleration+=np.clip(desired-acceleration,-.15,.15)
            following=max(0.,velocity+.1*acceleration);progress.append(min(spatial.length,progress[-1]+.05*(velocity+following)));velocity=following
        reference=np.zeros((251,11));reference[:,:3]=spatial.interpolate(np.array(progress),as_array=True);references.append(reference)
    simulator=PDMSimulator(TrajectorySampling(num_poses=250,interval_length=.1))
    # State dimension is provided by the existing planner, avoiding a guessed interface.
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array
    dimension=len(ego_state_to_state_array(ego));expanded=np.zeros((len(references),251,dimension));expanded[:,:,:3]=np.array(references)[:,:,:3]
    tracked=simulator.simulate_proposals(expanded,ego);tracking=[]
    for speed,states in zip(speeds,tracked):
        boxes=[footprint(state[:3]) for state in states]
        road_ok=shapely.covers(road,boxes);collision=shapely.intersects(obstacles,boxes)
        tracking.append(dict(target_speed_mps=speed,static_collision_free_25s=bool(not collision.any()),on_road_25s=bool(road_ok.all()),first_static_collision_s=float(np.flatnonzero(collision)[0]*.1) if collision.any() else None,first_off_road_s=float(np.flatnonzero(~road_ok)[0]*.1) if (~road_ok).any() else None,final_route_progress_m=float(line.project(Point(*states[-1,:2]))-start_station),max_lateral_acceleration=float(abs(states[:,3]*states[:,9]).max()),min_longitudinal_acceleration=float(states[:,5].min()),max_longitudinal_acceleration=float(states[:,5].max())))
    np.savez_compressed(bootstrap.OUTPUT/'tracked_detours.npz',references=expanded,tracked=tracked)
    report['tracking_diagnostic_25s']=tracking
    report['tracking_scope']='Existing PDM LQR/bicycle model, five jerk-limited target-speed profiles over25s. Static geometry only; no E-NDPNet, moving traffic, standard scorer, or closed-loop benchmark result.'
(bootstrap.OUTPUT/'search_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
