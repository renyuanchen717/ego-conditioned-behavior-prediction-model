"""Current-call footprint cache for IDM leader distance queries."""
import numpy as np
import shapely

def leading_boxes(poses, vehicle, cache):
    keys=[tuple(pose) for pose in poses]
    missing=list(dict.fromkeys(k for k in keys if k not in cache))
    if missing:
        values=np.asarray(missing)
        h=values[:,2,None]
        along=np.concatenate((np.cos(h),np.sin(h)),axis=1)
        left=np.concatenate((np.cos(h+np.pi/2),np.sin(h+np.pi/2)),axis=1)
        center=values[:,:2]+vehicle.rear_axle_to_center*along
        lon=np.array([1,-1,-1,1])[None,:,None]*(vehicle.length/2)
        lat=np.array([1,1,-1,-1])[None,:,None]*(vehicle.width/2)
        # nuPlan first computes the offset from center then adds the center.
        coords=center[:,None,:]+(lat*left[:,None,:]+lon*along[:,None,:])
        cache.update(zip(missing,shapely.polygons(coords)))
    return [cache[k] for k in keys]
