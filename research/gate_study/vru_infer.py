"""Vehicle A4, pedestrian adaptation and cyclist A2 with protected proposals."""
import torch
from torch import nn
from vru import hidden,dest,load,trained
from online.head import ModeHead

class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=trained('joint')
        self.ped=nn.Linear(128,17).cuda()
        self.ped.load_state_dict({k:v[:17] for k,v in load(dest/'typed.pt').items()})
        for name,width in [('rank',1),('offset',16)]:
            head=ModeHead(width).cuda()
            head.load_state_dict(load(dest.parent/'residual_247'/(name+'.pt')))
            setattr(self,name,head)
        self.eval()
        self.layout=None

    def prepare(self,types):
        # Once per scene. Prefer CPU metadata to avoid sync during the plan loop.
        types=types.cpu().reshape(-1)
        self.layout=(len(types),bool((types==2).any()),(types==3).nonzero().flatten().cuda())

    def forward(self,f,a):
        if self.layout is None:raise RuntimeError('Call prepare for each scene')
        n,ped,bike=self.layout
        assert len(f)%n==0
        h=hidden(self.net,f,a)
        u=self.net.head[2](h)
        if ped:u=u+f[:,:,20:21]*self.ped(h)
        z,l=u[:,:,1:].reshape(-1,6,8,2),u[:,:,0]+f[:,:,0]
        if len(bike):
            idx=(torch.arange(len(f)//n,device=f.device)[:,None]*n+bike).flatten()
            x,b=f.index_select(0,idx),a.index_select(0,idx)
            l.index_copy_(0,idx,x[:,:,0]+self.rank(x,b).squeeze(-1))
            z.index_copy_(0,idx,self.offset(x,b).reshape(-1,6,8,2))
        return z,l
