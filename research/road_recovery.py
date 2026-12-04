"""Road-edge intervention from the current HD map and controller rollouts."""
import numpy as np
import shapely

def edge_excursion(surface, states, vehicle):
    poses=states[:,1:41:2,:3]
    front=vehicle.rear_axle_to_center+vehicle.length/2
    dx=np.array([front,front-vehicle.length,front-vehicle.length,front])
    dy=.5*vehicle.width*np.array([1,1,-1,-1])
    c,s=np.cos(poses[...,2,None]),np.sin(poses[...,2,None])
    xy=np.stack([poses[...,0,None]+c*dx-s*dy,poses[...,1,None]+s*dx+c*dy],axis=-1)
    outside=~shapely.contains_xy(surface,xy[...,0],xy[...,1])
    distances=np.zeros(outside.shape)
    if outside.any():
        distances[outside]=shapely.distance(surface,shapely.points(xy[outside]))
    return distances.max(axis=-1)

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
