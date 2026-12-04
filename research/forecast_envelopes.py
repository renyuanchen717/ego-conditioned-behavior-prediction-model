"""Identify forecast replacements whose polygons could affect a queried ego footprint."""
import numpy as np
import shapely


def relevant_forecasts(scorer, observation, predicted, ids, objects):
    poses = scorer._states
    candidates, horizon = poses.shape[:2]
    offsets = (0, 3, 6, 9)
    ticks = horizon + max(offsets)
    original = np.full((len(ids),ticks,4),np.nan)
    for t in range(ticks):
        occupancy = observation[t]
        pairs = [(i,occupancy.token_to_idx[uid]) for i,uid in enumerate(ids) if uid in occupancy.token_to_idx]
        if pairs:
            dst,src = np.asarray(pairs).T
            original[dst,t] = shapely.bounds(occupancy._geometries[src])
    radius = np.array([np.hypot(objects[u].box.length,objects[u].box.width)/2 for u in ids])
    # A circle enclosing a rotated box bounds every orientation. Pad for arithmetic roundoff.
    radius = radius[None,:,None] + 1e-6
    xy = predicted[:,:,:ticks,:2]
    xmin, ymin = xy[...,0]-radius, xy[...,1]-radius
    xmax, ymax = xy[...,0]+radius, xy[...,1]+radius
    corners = scorer._ego_coords[:,:,:4]
    lo,hi = corners.min(axis=2)-1e-6,corners.max(axis=2)+1e-6
    speed=np.hypot(poses[:,:,3],poses[:,:,4])
    velocity=speed[...,None]*np.stack((np.cos(poses[:,:,2]),np.sin(poses[:,:,2])),axis=-1)
    relevant=np.zeros((candidates,len(ids)),dtype=bool)
    for offset in offsets:
        shift=velocity*(float(offset)*scorer._proposal_sampling.interval_length)
        lower=(lo+shift)[:,None];upper=(hi+shift)[:,None]
        time=slice(offset,offset+horizon)
        ref=original[:,time]
        before=(lower[...,0]<=ref[...,2])&(upper[...,0]>=ref[...,0])&(lower[...,1]<=ref[...,3])&(upper[...,1]>=ref[...,1])
        after=(lower[...,0]<=xmax[:,:,time])&(upper[...,0]>=xmin[:,:,time])&(lower[...,1]<=ymax[:,:,time])&(upper[...,1]>=ymin[:,:,time])
        relevant |= (before|after).any(axis=-1)
    return relevant
