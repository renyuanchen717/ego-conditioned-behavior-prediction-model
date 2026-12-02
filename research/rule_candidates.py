"""Rule-based route refresh, adjacent-lane paths and jerk-limited stopping profiles."""
import numpy as np
from shapely.geometry import Point
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_proposal import PDMProposalManager
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath

def refresh_paths(base,ego,adjacent=False,persist=False,connectors=False):
    current=base._get_starting_lane(ego)
    paths=base._get_proposal_paths(current)
    added=[]
    if adjacent:
        layers=[SemanticMapLayer.LANE]+([SemanticMapLayer.LANE_CONNECTOR] if connectors else [])
        nearby=base._map_api.get_proximal_map_objects(ego.rear_axle.point,15,layers)
        lanes=[lane for layer in layers for lane in nearby[layer]]
        candidates=[]
        c,s=np.cos(ego.rear_axle.heading),np.sin(ego.rear_axle.heading)
        for lane in lanes:
            if lane.id==current.id or lane.id not in base._route_lane_dict:continue
            line=lane.baseline_path.linestring
            point=line.interpolate(line.project(Point(*ego.rear_axle.point.array)))
            local=(np.array([point.x,point.y])-ego.rear_axle.point.array)@np.array([[c,-s],[s,c]])
            nearest=min(lane.baseline_path.discrete_path,key=lambda p:(p.x-point.x)**2+(p.y-point.y)**2)
            angle=np.arctan2(np.sin(nearest.heading-ego.rear_axle.heading),np.cos(nearest.heading-ego.rear_axle.heading))
            if abs(local[0])>6 or not 1.8<abs(local[1])<7 or abs(angle)>.65:continue
            candidates.append((float(abs(local[1])),str(lane.id),lane,int(np.sign(local[1]))))
        sides=set()
        for _,uid,lane,side in sorted(candidates):
            if side in sides:continue
            points=base._get_discrete_centerline(lane)
            if len(points)<2:continue
            paths.append(PDMPath(points));added.append(uid);sides.add(side)
    if persist:
        cache=getattr(base,'_research_path_cache',{})
        for uid,path in zip(added,paths[-len(added):] if added else []):
            cache[uid]=(path,base._iteration)
        for uid,(path,seen) in sorted(cache.items()):
            if uid in added or uid==str(current.id) or base._iteration-seen>100:continue
            projection=path.linestring.project(Point(*ego.rear_axle.point.array))
            pose=path.interpolate(np.array([projection]),as_array=True)[0]
            angle=np.arctan2(np.sin(pose[2]-ego.rear_axle.heading),np.cos(pose[2]-ego.rear_axle.heading))
            if path.length-projection<10 or np.linalg.norm(pose[:2]-ego.rear_axle.point.array)>7 or abs(angle)>.8:continue
            if len(added)>=4:break
            paths.append(path);added.append(uid)
        base._research_path_cache={uid:value for uid,value in cache.items() if base._iteration-value[1]<=100}
    base._proposal_manager=PDMProposalManager(paths,base._idm_policies)
    base._proposal_manager.update(current.speed_limit_mps)
    return added

def stopping_references(base,ego,state_size,decelerations=(2.,4.),hard_stop=False):
    path=base._centerline
    start=float(path.linestring.project(Point(*ego.rear_axle.point.array)))
    references=[]
    for deceleration in list(decelerations)+([6. if hard_stop is True else float(hard_stop)] if hard_stop else []):
        velocity=float(ego.dynamic_car_state.speed)
        acceleration=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
        progress=[start]
        for _ in range(80):
            jerk_step=(4. if deceleration>=8 else 2.) if deceleration>=6 else .4
            acceleration += np.clip(-deceleration-acceleration,-jerk_step,jerk_step)
            following=max(0.,velocity+acceleration*.1)
            progress.append(progress[-1]+(velocity+following)*.05)
            velocity=following
        reference=np.zeros((81,state_size))
        reference[:,:3]=path.interpolate(np.array(progress),as_array=True)
        references.append(reference)
    return np.array(references)

def free_flow_references(base,ego,state_size,offsets=(-3.,-2.,-1.,0.,1.,2.,3.),relative=False,smooth=False,target_speeds=(3.,6.)):
    """Low-speed alternatives not clamped by IDM's selected leading object.

    These are proposals only: controller rollout and conditional PDM collision,
    drivable-area, direction, TTC and comfort checks still decide execution.
    """
    path=base._centerline
    start=float(path.linestring.project(Point(*ego.rear_axle.point.array)))
    current_offset=0.
    if relative or smooth:
        pose=path.interpolate(np.array([start]),as_array=True)[0]
        current_offset=(ego.rear_axle.point.array-pose[:2])@np.array([-np.sin(pose[2]),np.cos(pose[2])])
        if relative:offsets=np.asarray(offsets)+current_offset
    references=[]
    for target_speed in target_speeds:
        velocity=float(ego.dynamic_car_state.speed)
        acceleration=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
        progress=[start]
        for _ in range(80):
            desired=np.clip((target_speed-velocity),-2.,1.)
            acceleration+=np.clip(desired-acceleration,-.15,.15)
            following=max(0.,velocity+.1*acceleration)
            progress.append(progress[-1]+.05*(velocity+following));velocity=following
        center=path.interpolate(np.array(progress),as_array=True)
        for offset in offsets:
            reference=np.zeros((81,state_size));reference[:,:3]=center
            lateral=offset
            if smooth:
                fraction=np.clip((np.array(progress)-start)/20.,0,1)
                blend=10*fraction**3-15*fraction**4+6*fraction**5
                lateral=current_offset+(offset-current_offset)*blend
            reference[:,0]-=lateral*np.sin(center[:,2]);reference[:,1]+=lateral*np.cos(center[:,2])
            if smooth:
                derivative=np.gradient(reference[:,:2],axis=0)
                moving=np.linalg.norm(derivative,axis=-1)>1e-6
                reference[moving,2]=np.arctan2(derivative[moving,1],derivative[moving,0])
                reference[0,:3]=ego.rear_axle.serialize()
            references.append(reference)
    return np.array(references)

def stationary_blockers(base,ego,observation,max_distance=45.,include_static=False):
    """Observed stationary vehicles in the route corridor; no scenario labels."""
    line=base._centerline.linestring
    start=line.project(Point(*ego.center.point.array));blockers=[]
    for obj in observation.tracked_objects.tracked_objects:
        kind=obj.tracked_object_type.name
        if kind=='VEHICLE':
            if np.hypot(obj.velocity.x,obj.velocity.y)>.5:continue
        elif not (include_static and kind in ('TRAFFIC_CONE','BARRIER','GENERIC_OBJECT')):continue
        point=Point(*obj.center.point.array);ahead=line.project(point)-start
        if 3.<ahead<max_distance and line.distance(point)<(ego.car_footprint.width+obj.box.width)/2+.2:
            blockers.append(obj.track_token)
    return sorted(blockers)

def approaching_red_signal(base, ego, lights):
    """Check for a red connector ahead along the current route reference."""
    line=base._centerline.linestring
    progress=line.project(Point(*ego.rear_axle.point.array))
    for light in lights:
        lane=base._route_lane_dict.get(str(light.lane_connector_id))
        if lane is None or light.status.name!='RED':continue
        stop=lane.baseline_path.discrete_path[0]
        distance=line.project(Point(stop.x,stop.y))-progress
        if -2<=distance<=50:return True
    return False

def crosswise_blockers(base,ego,observation,blockers,lights,minimum_angle=.7):
    """Observed crosswise stopped vehicles, excluding approaches to a red signal."""
    if approaching_red_signal(base,ego,lights):return []
    line=base._centerline.linestring
    selected=[]
    for obj in observation.tracked_objects:
        if obj.track_token not in blockers or obj.tracked_object_type.name!='VEHICLE':continue
        projection=line.project(Point(*obj.center.point.array))
        heading=base._centerline.interpolate(np.array([projection]),as_array=True)[0,2]
        difference=abs(np.arctan2(np.sin(obj.center.heading-heading),np.cos(obj.center.heading-heading)))
        if min(difference,np.pi-difference)>minimum_angle:selected.append(obj.track_token)
    return sorted(selected)

def geometry_bypass_references(base,ego,observation,blocker_ids,state_size):
    """Smooth lateral clearance proposals around an observed stationary cluster."""
    path=base._centerline;line=path.linestring
    start=line.project(Point(*ego.rear_axle.point.array))
    objects=[o for o in observation.tracked_objects if o.tracked_object_type.name=='VEHICLE' and np.hypot(o.velocity.x,o.velocity.y)<.5]
    primary=[line.project(Point(*o.center.point.array)) for o in objects if o.track_token in blocker_ids]
    if not primary:return np.empty((0,81,state_size)),{}
    cluster=[o for o in objects if min(primary)-10<=line.project(Point(*o.center.point.array))<=max(primary)+10 and line.distance(Point(*o.center.point.array))<6]
    longitudinal=[];lateral=[]
    for obj in cluster:
        for xy in np.asarray(obj.box.geometry.exterior.coords)[:,:2]:
            station=line.project(Point(*xy));pose=path.interpolate(np.array([station]),as_array=True)[0]
            longitudinal.append(station);lateral.append((xy-pose[:2])@np.array([-np.sin(pose[2]),np.cos(pose[2])]))
    margin=ego.car_footprint.width/2+.4
    left=max(lateral)+margin;right=min(lateral)-margin
    offsets=sorted(set(float(x) for x in [left,left+.5,right,right-.5] if abs(x)<=6))
    pose=path.interpolate(np.array([start]),as_array=True)[0]
    current_offset=(ego.rear_axle.point.array-pose[:2])@np.array([-np.sin(pose[2]),np.cos(pose[2])])
    front=ego.car_footprint.vehicle_parameters.rear_axle_to_center+ego.car_footprint.length/2
    transition=max(4.,min(20.,min(longitudinal)-start-front-1.))
    return_start=max(transition+2.,max(longitudinal)-start+front+2.)
    def blend(x):
        x=np.clip(x,0,1);return 10*x**3-15*x**4+6*x**5
    references=[]
    for target_speed in (3.,6.):
        velocity=float(ego.dynamic_car_state.speed);acceleration=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x);progress=[start]
        for _ in range(80):
            desired=np.clip(target_speed-velocity,-2.,1.);acceleration+=np.clip(desired-acceleration,-.15,.15)
            following=max(0.,velocity+.1*acceleration);progress.append(progress[-1]+.05*(velocity+following));velocity=following
        progress=np.array(progress);center=path.interpolate(progress,as_array=True);distance=progress-start
        for offset in offsets:
            displacement=(current_offset+(offset-current_offset)*blend(distance/transition))*(1-blend((distance-return_start)/20.))
            reference=np.zeros((81,state_size));reference[:,:3]=center
            reference[:,0]-=displacement*np.sin(center[:,2]);reference[:,1]+=displacement*np.cos(center[:,2])
            derivative=np.gradient(reference[:,:2],axis=0);moving=np.linalg.norm(derivative,axis=-1)>1e-6
            reference[moving,2]=np.arctan2(derivative[moving,1],derivative[moving,0]);reference[0,:3]=ego.rear_axle.serialize();references.append(reference)
    details=dict(cluster=[o.track_token for o in cluster],offsets_m=offsets,transition_m=transition,return_start_m=return_start,front_of_cluster_m=min(longitudinal)-start)
    return np.array(references).reshape(-1,81,state_size),details

def parallel_goal_lane(base,ego,goal,max_distance=400.):
    """Expose adjacent paths when a nearby aligned mission goal is off centerline."""
    delta=goal.point.array-ego.rear_axle.point.array
    if np.linalg.norm(delta)>max_distance:return False
    line=base._centerline.linestring;point=Point(*goal.point.array)
    projection=line.project(point);current=line.project(Point(*ego.rear_axle.point.array))
    if not current+5<projection<line.length-1:return False
    pose=base._centerline.interpolate(np.array([projection]),as_array=True)[0]
    angle=np.arctan2(np.sin(pose[2]-goal.heading),np.cos(pose[2]-goal.heading))
    return bool(1.8<line.distance(point)<25 and abs(angle)<.5)
