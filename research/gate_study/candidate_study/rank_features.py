"""Features of frozen native candidates. Coordinates use the target's current heading."""
import torch
from interaction_k12.frames import to_local

def feature_matrix(native, prob, origin, yaw, types, ego_current, ego_plan):
    traj = native[:,:,9::10,:]
    plan = to_local(ego_plan[:,9::10], origin[:,None], yaw[:,None])
    current = to_local(ego_current, origin, yaw)
    def shared(x):
        return x[:,None].expand(-1,6,-1)
    base = torch.cat([prob.clamp_min(1e-8).log().unsqueeze(-1), traj.flatten(2)/30,
                      shared(current)/30, shared(torch.stack([types==k for k in (1,2,3)],-1))],-1)
    delta = traj - plan[:,None]
    dist = torch.cdist(traj,plan[:,None].expand_as(traj))
    min_dist, nearest = dist.min(-1)
    lag = nearest - torch.arange(8,device=dist.device)
    extra = torch.cat([delta.flatten(2)/30, min_dist/30, lag/8],-1)
    return torch.cat([base,extra],-1)

BASE_DIM = 22
