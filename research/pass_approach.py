"""Value progress along an observed, collision-checked passing path before the blockage."""
import numpy as np
import shapely


def approach_credit(planner, ego, observation, tracked):
    indices = np.asarray(planner.lattice_indices, dtype=int)
    credit = np.zeros(len(tracked))
    if not len(indices) or not planner.blockers:
        return credit
    poses = tracked[indices, 2:61:2, :3]
    vp = ego.car_footprint.vehicle_parameters
    front = vp.rear_axle_to_center + vp.length/2
    rear = front - vp.length
    dx = np.array([front,rear,rear,front])
    dy = np.array([1,1,-1,-1])*vp.width/2
    c,s = np.cos(poses[...,2,None]),np.sin(poses[...,2,None])
    boxes = shapely.polygons(np.stack([poses[...,0,None]+c*dx-s*dy,
                                       poses[...,1,None]+s*dx+c*dy],axis=-1))
    stationary = [o.box.geometry for o in observation.tracked_objects
                  if o.tracked_object_type.name in ('TRAFFIC_CONE','BARRIER','GENERIC_OBJECT')
                  or (o.tracked_object_type.name=='VEHICLE' and np.hypot(o.velocity.x,o.velocity.y)<.5)]
    road = planner.base._drivable_area_map.surface
    obstacles = shapely.union_all(stationary).buffer(.12)
    shapely.prepare(obstacles)
    free = shapely.covers(road,boxes).all(axis=1) & ~shapely.intersects(obstacles,boxes).any(axis=1)
    latest = poses[:,-1,:2]
    line = planner.base._centerline.linestring
    start = line.project(shapely.Point(ego.rear_axle.point.array))
    progress = shapely.line_locate_point(line,shapely.points(latest)) - start
    credit[indices] = free * np.clip(progress / 10., 0., 1.)
    return credit
