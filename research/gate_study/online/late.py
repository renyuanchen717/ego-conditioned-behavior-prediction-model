"""Per-plan discounted overlap severity from six marginal trajectories."""
import numpy as np
import torch

def severity(ego, trajectories, probs, sizes, ego_size, temperature):
    # All geometry is in each target's local frame. Time indices 50..79 = 5.1..8 s.
    diff=torch.diff(trajectories,dim=-2,prepend=torch.zeros_like(trajectories[...,:1,:]))
    moving=diff.square().sum(-1)>.05**2
    index=torch.arange(1,81,device=diff.device)
    last=(moving*index).cummax(-1).values[...,50:]
    heading=torch.atan2(diff[...,1],diff[...,0])
    h=torch.nn.functional.pad(heading,(1,0)).gather(-1,last)
    e=ego[:,:,None,50:]
    angle=e[...,2]
    dx,dy=(e[...,:2]-trajectories[...,50:,:]).unbind(-1)
    ec,es=angle.cos(),angle.sin()
    ac,ass=h.cos(),h.sin()
    c=(angle-h).cos().abs()
    s=(angle-h).sin().abs()
    el,ew=ego_size[0]/2,ego_size[1]/2
    al,aw=(sizes[None,:,None,None,:]/2).unbind(-1)
    hit=((ec*dx+es*dy).abs()<=el+al*c+aw*s)&((ec*dy-es*dx).abs()<=ew+al*s+aw*c)
    hit &= ((ac*dx+ass*dy).abs()<=al+el*c+ew*s)&((ac*dy-ass*dx).abs()<=aw+el*s+ew*c)
    discount=torch.linspace(1,.5,30,device=diff.device)
    # Require at least two adjacent samples. Charge each mode at most once.
    cost=((hit[...,1:]&hit[...,:-1])*discount[:-1]).amax(-1)
    p=(probs.clamp_min(1e-12).log()/temperature).softmax(-1)
    return (p*cost).sum(-1).amax(-1).clamp(0,1)

class LateRisk:
    def __init__(self,features,plans,ids,objects,vp,temperature,take,inverse):
        assert ids==features['metadata']['track_ids']
        self.temp=temperature
        self.take=torch.as_tensor(take,device='cuda')
        self.inverse=torch.as_tensor(inverse,device='cuda')
        self.plan=torch.as_tensor(plans,device='cuda',dtype=torch.float32)
        self.origin=features['origin'].cuda()
        self.yaw=features['yaw'].cuda()
        self.size=torch.tensor([[objects[u].box.length,objects[u].box.width] for u in ids],device='cuda')
        self.ego=(vp.length,vp.width)
        self.risk=self.plan.new_full((len(plans),),float('nan'))

    def add(self,idx,mu,p):
        z=self.plan[idx,None]
        dx,dy=(z[...,:2]-self.origin[None,:,None]).unbind(-1)
        c=self.yaw.cos()[None,:,None]
        s=self.yaw.sin()[None,:,None]
        local=torch.stack([dx*c+dy*s,dy*c-dx*s,z[...,2]-self.yaw[None,:,None]],-1)
        self.risk[idx]=severity(local,mu,p,self.size,self.ego,self.temp)

    def expanded(self):
        scores=self.risk[self.take][self.inverse].cpu().numpy()
        assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
        return scores

def penalize(scores,risk,weight):
    if not 0<=weight<1:raise ValueError(weight)
    return scores*(1-weight*risk)
