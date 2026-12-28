import torch
from torch import nn
from torch.nn import functional as F

class ModeHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.mode=nn.Sequential(nn.Linear(54,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64))
        self.scene=nn.Linear(128,32)
        self.head=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,dim))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,features,agent):
        h=self.mode(features)
        z=torch.cat([h.mean(1),self.scene(agent)],1)
        return self.head(torch.cat([h,z[:,None].expand(-1,6,-1)],2))

def interpolate(ctrl):
    # One displacement per second, zero at t=0. All 80 frames retained.
    points=ctrl.reshape(-1,8,2).transpose(1,2)
    delta=F.interpolate(F.pad(points,(1,0)),size=81,mode='linear',align_corners=True)
    return delta[:,:,1:].transpose(1,2).reshape(-1,6,80,2)
