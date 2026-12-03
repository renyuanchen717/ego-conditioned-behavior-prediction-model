"""Score clearance from the current footprints of observed stationary obstructions."""
import numpy as np
import shapely


def first_contact(planner, ego, obs, tracked):
    ids = set(planner.blockers)
    shapes = [o.box.geometry for o in obs.tracked_objects
              if o.track_token in ids or o.tracked_object_type.name in ('TRAFFIC_CONE','BARRIER','GENERIC_OBJECT')
              or (o.tracked_object_type.name=='VEHICLE' and np.hypot(o.velocity.x,o.velocity.y)<.3)]
    limit = 50
    if not shapes:
        return np.full(len(tracked),np.inf)
    stationary = shapely.union_all(shapes).buffer(.08)
    shapely.prepare(stationary)
    poses = tracked[:,1:limit+1,:3]
    vp = ego.car_footprint.vehicle_parameters
    front = vp.rear_axle_to_center + vp.length/2
    rear = front-vp.length
    dx = np.array([front,rear,rear,front])
    dy = .5*vp.width*np.array([1,1,-1,-1])
    c,s = np.cos(poses[...,2,None]),np.sin(poses[...,2,None])
    boxes = shapely.polygons(np.stack([poses[...,0,None]+c*dx-s*dy,
                                       poses[...,1,None]+s*dx+c*dy],axis=-1))
    conflict = shapely.intersects(stationary,boxes)
    return np.where(conflict.any(axis=1),.1*(conflict.argmax(axis=1)+1),np.inf)


def braking_reference(ego,state_size):
    """Brake from the actual rear-axle pose, preserving initial curvature."""
    vp=ego.car_footprint.vehicle_parameters
    x,y,h=ego.rear_axle.serialize()
    v=float(ego.dynamic_car_state.speed)
    a=float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
    k=np.tan(ego.tire_steering_angle)/vp.wheel_base
    out=np.zeros((81,state_size))
    out[0,:3]=[x,y,h]
    for i in range(1,81):
        a=max(-4.,a-.65)
        next_v=max(0.,v+.1*a)
        ds=(v+next_v)*.05
        x+=ds*np.cos(h+.5*k*ds)
        y+=ds*np.sin(h+.5*k*ds)
        h+=k*ds
        out[i,:3]=[x,y,h]
        v=next_v
    return out
