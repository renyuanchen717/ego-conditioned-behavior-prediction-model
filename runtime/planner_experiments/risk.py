"""Discrete-time marginal overlap risk, not joint collision probability."""
import numpy as np

def headings(xy, initial_xy, initial_heading, threshold=.05):
    xy=np.asarray(xy);previous=np.broadcast_to(initial_xy,xy.shape[:-2]+(2,))
    angle=np.broadcast_to(initial_heading,xy.shape[:-2]).copy();result=np.empty(xy.shape[:-1])
    for t in range(xy.shape[-2]):
        d=xy[...,t,:]-previous
        angle=np.where(np.linalg.norm(d,axis=-1)>threshold,np.arctan2(d[...,1],d[...,0]),angle)
        result[...,t]=angle;previous=xy[...,t,:]
    return result

def axes(yaw):
    u=np.stack([np.cos(yaw),np.sin(yaw)],-1)
    return u,np.stack([-u[...,1],u[...,0]],-1)

def obb_overlap(c1,h1,s1,c2,h2,s2,touch=True,eps=1e-9):
    """Broadcast OBB SAT; sizes are full length/width. Edge touching counts by default."""
    u,v=axes(h1);q,r=axes(h2);d=np.asarray(c2)-np.asarray(c1)
    s1=np.asarray(s1)/2;s2=np.asarray(s2)/2
    ext1=np.abs(u)*s1[...,0,None]+np.abs(v)*s1[...,1,None]
    ext2=np.abs(q)*s2[...,0,None]+np.abs(r)*s2[...,1,None]
    broad=np.all(np.abs(d)<=ext1+ext2+eps,axis=-1)
    separation=[]
    for a in (u,v,q,r):
        radius=(np.abs(np.sum(u*a,-1))*s1[...,0]+np.abs(np.sum(v*a,-1))*s1[...,1]
                +np.abs(np.sum(q*a,-1))*s2[...,0]+np.abs(np.sum(r*a,-1))*s2[...,1])
        separation.append(np.abs(np.sum(d*a,-1))-radius)
    gap=np.maximum.reduce(separation)
    hit=broad & (gap<=eps if touch else gap < -eps)
    return hit,gap

def marginal_risk(ego, agent_xy, probability, current_xy, current_yaw, sizes, ego_size, valid=None, chunk=4, max_mode=False, compute_clearance=False):
    """ego [C,T,3] box centers, agent [C,A,K,T,2], all world coordinates."""
    ego=np.asarray(ego);agent_xy=np.asarray(agent_xy);C,A,K,T,_=agent_xy.shape
    if A==0:return dict(risk=np.zeros(C),agent_risk=np.zeros((C,0)),cost=np.zeros((C,0,K),bool),first_overlap_s=np.zeros((C,0,K)),minimum_sat_gap_m=np.zeros((C,0,K)),closest_sat_gap_time_s=np.zeros((C,0,K)))
    if valid is None:valid=np.ones((C,A,K,T),bool)
    valid=np.broadcast_to(valid,(C,A,K,T))
    if not np.isfinite(agent_xy[valid]).all() or not np.isfinite(ego).all():raise ValueError('Nonfinite valid geometry')
    if not max_mode:
        probability=np.asarray(probability)
        if probability.shape!=(C,A,K) or not np.isfinite(probability).all() or (probability<0).any():raise ValueError('Invalid marginal probabilities')
        if not np.allclose(probability.sum(-1),1.,atol=1e-5):raise ValueError('Each agent must have normalized mode weights')
    costs=[];first=[];minimum=[];closest=[];clearances=[];clearance_times=[]
    for i in range(0,C,chunk):
        xy=np.where(valid[i:i+chunk,...,None],agent_xy[i:i+chunk],np.asarray(current_xy)[None,:,None,None,:])
        h=headings(xy,np.asarray(current_xy)[None,:,None,:],np.asarray(current_yaw)[None,:,None])
        hit,gap=obb_overlap(ego[i:i+chunk,None,None,:,:2],ego[i:i+chunk,None,None,:,2],np.asarray(ego_size),xy,h,np.asarray(sizes)[None,:,None,None,:])
        hit &= valid[i:i+chunk];cost=hit.any(-1);costs.append(cost)
        if compute_clearance:
            from .clearance import obb_clearance
            distance=obb_clearance(ego[i:i+chunk,None,None,:,:2],ego[i:i+chunk,None,None,:,2],np.asarray(ego_size),xy,h,np.asarray(sizes)[None,:,None,None,:])
            distance=np.where(valid[i:i+chunk],distance,np.inf);clearances.append(distance.min(-1));clearance_times.append((distance.argmin(-1)+1)*.1)
        first.append(np.where(cost,(hit.argmax(-1)+1)*.1,np.inf))
        gap=np.where(valid[i:i+chunk],gap,np.inf);minimum.append(gap.min(-1));closest.append((gap.argmin(-1)+1)*.1)
    cost=np.concatenate(costs);ar=cost.max(-1).astype(float) if max_mode else (probability*cost).sum(-1)
    result=dict(risk=ar.max(-1),agent_risk=ar,cost=cost,first_overlap_s=np.concatenate(first),minimum_sat_gap_m=np.concatenate(minimum),closest_sat_gap_time_s=np.concatenate(closest))
    if compute_clearance:result.update(minimum_clearance_m=np.concatenate(clearances),closest_clearance_time_s=np.concatenate(clearance_times))
    return result
