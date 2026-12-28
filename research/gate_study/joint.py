"""Shared six-mode decoder and class-specific absolute proposals."""
import sys,torch
import torch.nn.functional as F
from torch import nn
from novel import out,basis,expand,load
from novel_eval import shape

import os
from pathlib import Path
dest=Path(os.getenv('JOINT_WEIGHTS',out/'joint_v1'))
class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode=nn.Sequential(nn.Linear(54,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.scene=nn.Sequential(nn.Linear(128,64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,17))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,f,a):
        h=self.mode(f)
        z=torch.cat([h.mean(1),self.scene(a)],1)
        u=self.head(torch.cat([h,z[:,None].expand(-1,6,-1)],2))
        return u[:,:,1:].reshape(-1,6,8,2),u[:,:,0]+f[:,:,0]

class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(236,256),nn.LayerNorm(256),nn.SiLU(),
                               nn.Linear(256,192),nn.SiLU(),nn.Linear(192,119))
    def forward(self,f,a):
        x=self.net(torch.cat([f.mean(1),f.amax(1),a],1))
        return x[:,:112].reshape(-1,7,8,2)*10,x[:,112:]

def weights(v):
    z=[]
    for l,r,w in [(0,30,.30),(30,50,.35),(50,80,.35)]:
        m=v[:,l:r].float()
        z.append(w*m/m.sum(1,keepdim=True).clamp_min(1))
    t=torch.cat(z,1)
    t[:,79]+=.1*v[:,79]
    return t

def fit(t,role):
    torch.manual_seed(3407)
    motion=role=='motion'
    net=(Motion() if motion else Joint()).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    m=t['scene']%10!=0
    mat=basis()
    gt=t['gt']
    if motion:
        m=m&t['valid'].all(1)
        label=shape(gt[:,None])[:,0]
        freq=label[m].bincount(minlength=7)
        print('class counts',freq.tolist())
        scale=(freq.max()/freq.clamp_min(1))**.4
        scale=scale.clamp(max=8)
    w=weights(t['valid'])
    ids=m.nonzero().flatten()
    print(role,len(ids))
    for epoch in range(28):
        if epoch in (17,24):opt.param_groups[0]['lr']*=.25
        losses=[]
        for i in ids[torch.randperm(len(ids),device='cuda')].split(2048):
            ctrl,logits=net(t['features'][i],t['agent'][i])
            ar=torch.arange(len(i),device='cuda')
            if motion:
                j=label[i]
                e=(expand(ctrl[ar,j],mat)-gt[i]).norm(dim=-1)
                loss=((e*w[i]).sum(1)*scale[j]).mean()+F.cross_entropy(logits,j)
            else:
                delta=expand(ctrl,mat)
                pred=t['native'][i]+delta
                cost=((pred-gt[i,None]).norm(dim=-1)*w[i,None]).sum(2)
                c=cost.detach()
                best=c.argmin(1)
                gap=(c[:,:,None]-c[:,None,:]).clamp(0,10)
                rank=(gap*F.softplus(logits[:,:,None]-logits[:,None,:])).mean()
                top=logits.detach().argmax(1)
                extra=.20 if role=='joint' else .04
                reg=cost[ar,best].mean()+extra*cost[ar,top].mean()
                loss=reg+rank+.012*ctrl.abs().mean()+.006*ctrl.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            losses.append(loss.detach())
        if epoch%5==0 or epoch==27:print(role,epoch,float(torch.stack(losses).mean()),flush=True)
    torch.save(net.state_dict(),dest/(role+'.pt'))

def trained(role):
    net=Motion() if role=='motion' else Joint()
    net.load_state_dict(load(dest/(role+'.pt')))
    return net.cuda().eval()

if __name__=='__main__':
    from independent import read
    dest.mkdir(exist_ok=True)
    t,_=read(247,True)
    for name in sys.argv[1:]:fit(t,name)
