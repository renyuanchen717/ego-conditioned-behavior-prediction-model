"""Experimental observed-obstacle detours; every reference still needs scoring."""
import heapq
import time
import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from nuplan.common.actor_state.state_representation import StateSE2
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath


def search(base, ego, observation, max_expansions=20000, clearance=.3,
           heuristic_weight=1., rejoin_after_blockers=None, prebuffer_maps=False, steering_cost=0.):
    began=time.perf_counter();vp=ego.car_footprint.vehicle_parameters
    route=base._centerline;line=route.linestring;origin=ego.rear_axle.point.array
    start_station=line.project(Point(*origin))
    rejoin_distance=50.
    if rejoin_after_blockers:
        blocker_ids, rejoin_margin = rejoin_after_blockers
        stations = [line.project(Point(*o.center.point.array))
                    for o in observation.tracked_objects if o.track_token in blocker_ids]
        if stations:
            rejoin_distance = max(18., max(stations) - start_station + rejoin_margin)
    goal_station=min(start_station+rejoin_distance,route.length-1)
    goal=route.interpolate(np.array([goal_station]),as_array=True)[0]
    road=base._drivable_area_map.surface
    stationary=[o for o in observation.tracked_objects if o.tracked_object_type.name in ('TRAFFIC_CONE','BARRIER','GENERIC_OBJECT') or (o.tracked_object_type.name=='VEHICLE' and np.hypot(o.velocity.x,o.velocity.y)<.5)]
    obstacles=shapely.union_all([o.box.geometry for o in stationary])
    if prebuffer_maps:
        road=road.buffer(-clearance)
        obstacles=obstacles.buffer(clearance)
    shapely.prepare(road);shapely.prepare(obstacles)
    local=np.array([[vp.rear_axle_to_center+vp.length/2,vp.width/2],[vp.rear_axle_to_center+vp.length/2,-vp.width/2],[vp.rear_axle_to_center-vp.length/2,-vp.width/2],[vp.rear_axle_to_center-vp.length/2,vp.width/2]])
    def footprint(pose):
        x,y,h=pose;c,s=np.cos(h),np.sin(h)
        box=Polygon(local@np.array([[c,s],[-s,c]])+np.array([x,y]))
        return box if prebuffer_maps else box.buffer(clearance)
    def key(pose):return (round((pose[0]-origin[0])/.5),round((pose[1]-origin[1])/.5),round((pose[2]%(2*np.pi))/(np.pi/18))%36)
    def advance(pose,k,d):
        x,y,h=pose
        if abs(k)<1e-10:return (x+d*np.cos(h),y+d*np.sin(h),h)
        return (x+(np.sin(h+k*d)-np.sin(h))/k,y+(-np.cos(h+k*d)+np.cos(h))/k,h+k*d)
    def heuristic(pose):return max(0.,float(np.linalg.norm(np.array(pose[:2])-goal[:2]))-1.5)
    start=tuple(ego.rear_axle.serialize());nodes=[(start,-1,0.)];queue=[(heuristic(start),0)];best={key(start):0.};found=None;expansions=0
    initial_curvature = np.tan(ego.tire_steering_angle) / vp.wheel_base
    arrival_curvature = [initial_curvature]
    while queue and expansions<max_expansions:
        _,index=heapq.heappop(queue);pose,parent,cost=nodes[index]
        if cost>best.get(key(pose) + ((arrival_curvature[index],) if steering_cost and index else ()),float('inf'))+1e-8:continue
        expansions+=1;station=line.project(Point(*pose[:2]))
        angle=np.arctan2(np.sin(pose[2]-goal[2]),np.cos(pose[2]-goal[2]))
        if station>=goal_station-1 and np.linalg.norm(np.array(pose[:2])-goal[:2])<1.5 and abs(angle)<.5:
            found=index;break
        controls=(-.2,-.1,0.,.1,.2)
        children=[(advance(pose,k,.5),advance(pose,k,1.)) for k in controls]
        states=np.asarray(children)
        h=states[:,:,2,None]
        c,sn=np.cos(h),np.sin(h)
        corners=np.stack([states[:,:,0,None]+local[:,0]*c-local[:,1]*sn,
                          states[:,:,1,None]+local[:,0]*sn+local[:,1]*c],axis=-1)
        boxes=shapely.polygons(corners)
        if not prebuffer_maps:
            boxes=shapely.buffer(boxes,clearance,quad_segs=16)
        valid=shapely.covers(road,boxes).all(axis=1) & ~shapely.intersects(obstacles,boxes).any(axis=1)
        for curvature,(_,end),ok in zip(controls,children,valid):
            if not ok or np.linalg.norm(np.asarray(end[:2])-origin)>75:continue
            # Integrate a steering-change cost in addition to arc length. Keep the
            # incoming steering in the search state because it affects the next cost.
            change = abs(curvature-arrival_curvature[index])
            new_cost = cost + 1. + .15*abs(curvature) + steering_cost*change
            state_key = key(end) + ((curvature,) if steering_cost else ())
            if new_cost>=best.get(state_key,float('inf'))-1e-8:continue
            best[state_key]=new_cost;arrival_curvature.append(curvature);nodes.append((end,index,new_cost));heapq.heappush(queue,(new_cost+heuristic_weight*heuristic(end),len(nodes)-1))
    report=dict(found=found is not None,expansions=expansions,search_s=time.perf_counter()-began,clearance_m=clearance)
    if rejoin_after_blockers:
        report.update(rejoin_distance_m=rejoin_distance, heuristic_weight=heuristic_weight)
    if found is None:return None,None,report
    poses=[];chosen=found
    while chosen!=-1:
        pose,parent,_=nodes[chosen];poses.append(pose);chosen=parent
    poses=np.array(poses[::-1]);end_station=line.project(Point(*poses[-1,:2]))
    tail=route.interpolate(np.arange(end_station+1,min(end_station+85,route.length),1.),as_array=True)
    if len(tail):poses=np.concatenate([poses,tail])
    return PDMPath([StateSE2(*pose) for pose in poses]),goal[:2],report


def references(planner, ego, observation, lights, state_size):
    from rule_candidates import crosswise_blockers
    b=planner.base
    ids=crosswise_blockers(b,ego,observation,getattr(planner,'blockers',[]),lights,minimum_angle=-1. if planner.config.get('lattice_any_stationary') else .7)
    cached=getattr(planner,'lattice_path',None);report=dict(active=False,blockers=ids)
    if cached is not None and np.linalg.norm(ego.rear_axle.point.array-planner.lattice_goal)<3:
        cached=None;planner.lattice_path=None
    if cached is not None and cached.linestring.distance(Point(*ego.rear_axle.point.array))>2.5:
        cached=None;planner.lattice_path=None
    prior_path = cached
    prior_goal = getattr(planner, 'lattice_goal', None)
    refresh = cached is not None and getattr(planner, 'refresh_pass', False)
    if (cached is None or refresh) and ids and ego.dynamic_car_state.speed<9 and b._iteration-getattr(planner,'lattice_last_search',-100)>=30:
        planner.lattice_last_search=b._iteration
        margin = planner.config.get('lattice_rejoin_margin')
        options=dict(
            steering_cost=planner.config.get('lattice_steering_cost', 0.),
            heuristic_weight=planner.config.get('lattice_heuristic_weight', 1.),
            rejoin_after_blockers=(set(ids), margin) if margin is not None else None,
            prebuffer_maps=planner.config.get('lattice_prebuffer_maps', False))
        cached,goal,diagnostic=search(b, ego, observation, clearance=planner.config['passing_room_m'], **options)
        if cached is None:
            wide_attempt=diagnostic
            cached,goal,diagnostic=search(b, ego, observation, clearance=.3, **options)
            diagnostic.update(wide_attempt=wide_attempt, search_s=wide_attempt['search_s']+diagnostic['search_s'])
        fallback_clearance=planner.config.get('lattice_fallback_clearance')
        if cached is None and fallback_clearance is not None:
            assert 0 < fallback_clearance < .3
            first_attempt=diagnostic
            cached,goal,diagnostic=search(b, ego, observation, clearance=fallback_clearance, **options)
            diagnostic.update(first_attempt=first_attempt, search_s=first_attempt['search_s']+diagnostic['search_s'])
        if cached is not None:
            planner.narrow_path = None
            if diagnostic['clearance_m'] > .3:
                # Keep the compact route too. A wide pass may require lateral
                # motion that the controller cannot execute at the current speed.
                compact_options = dict(options, steering_cost=0.)
                narrow, _, detail = search(b, ego, observation, clearance=.3,
                                           max_expansions=5500, **compact_options)
                diagnostic['compact_search'] = detail
                if narrow is not None:
                    stations = np.arange(2., min(30., narrow.length, cached.length), 2.)
                    if len(stations):
                        difference = np.linalg.norm(narrow.interpolate(stations, as_array=True)[:,:2]
                                                    - cached.interpolate(stations, as_array=True)[:,:2], axis=1)
                        if difference.max() > .25:
                            planner.narrow_path = narrow
        if refresh:
            diagnostic['refresh_after_failed_rollouts'] = True
            if cached is None:
                cached, goal = prior_path, prior_goal
                diagnostic['retained_previous_path'] = True
        planner.lattice_path=cached;planner.lattice_goal=goal;report.update(diagnostic)
    if cached is None:return np.empty((0,81,state_size)),report
    start=cached.linestring.project(Point(*ego.rear_axle.point.array))
    result=path_references(cached, ego, state_size)
    narrow = getattr(planner, 'narrow_path', None)
    if narrow is not None and ids and narrow.linestring.distance(Point(*ego.rear_axle.point.array)) < 2.5:
        result.extend(path_references(narrow, ego, state_size))
        report['compact_candidates'] = True
    report.update(active=True,path_distance_m=float(cached.linestring.distance(Point(*ego.rear_axle.point.array))),remaining_path_m=float(cached.length-start))
    return np.array(result),report


def path_references(cached, ego, state_size):
    start=cached.linestring.project(Point(*ego.rear_axle.point.array));result=[]
    for target_speed in (2.,3.):
        velocity=float(ego.dynamic_car_state.speed);acceleration=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x);progress=[start]
        for _ in range(80):
            desired=np.clip(target_speed-velocity,-2.,1.);acceleration+=np.clip(desired-acceleration,-.15,.15)
            following=max(0.,velocity+.1*acceleration);progress.append(min(cached.length,progress[-1]+.05*(velocity+following)));velocity=following
        reference=np.zeros((81,state_size));reference[:,:3]=cached.interpolate(np.array(progress),as_array=True);result.append(reference)
    return result
