"""Frozen A2 + four absolute local motion proposals. No test inputs."""
import torch
from torch import nn
import torch.nn.functional as F
from audit import out,load
from online.head import ModeHead,interpolate

dest=out/'novel_v1'
def frozen():
    heads=[]
    for k,w in [('rank',1),('offset',16)]:
        net=ModeHead(w)
        net.load_state_dict(load(out/'residual_247'/(k+'.pt')))
        heads.append(net.cuda().eval().requires_grad_(False))
    return heads

class Proposal(nn.Module):
    def __init__(self,condition=True):
        super().__init__()
        self.condition=condition
        self.core=nn.Sequential(nn.Linear(236,192),nn.LayerNorm(192),nn.SiLU(),
                                nn.Linear(192,192),nn.SiLU(),nn.Linear(192,68))
    def inputs(self,f,a):
        if not self.condition:f=F.pad(f[:,:,:22],(0,32))
        return torch.cat((f.mean(1),f.amax(1),a),1)
    def forward(self,x):
        z=self.core(x)
        # Absolute positions at 1,2,...,8 seconds in the agent frame.
        return z[:,:64].reshape(-1,4,8,2)*10,z[:,64:]

def basis():
    return F.interpolate(F.pad(torch.eye(8,device='cuda')[:,None],(1,0)),size=81,
                         mode='linear',align_corners=True)[:,0,1:].contiguous()

def expand(z,mat):
    return (z.transpose(-1,-2).contiguous()@mat).transpose(-1,-2)

def fit(t,base,condition):
    torch.manual_seed(3407)
    net=Proposal(condition).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    sel=(t['scene']%10!=0)&t['valid'].all(1)
    ids=sel.nonzero().flatten()
    print('condition',condition,'train',len(ids))
    x=net.inputs(t['features'],t['agent'])
    gt=t['gt'][:,9::10]
    weight=gt.new_tensor([.1,.1,.1,.175,.175,.35/3,.35/3,.35/3+.10])
    # Prioritize failures of the frozen six. Supervise scores by improvement per proposal.
    hard=(1+base).clamp_max(8)
    for epoch in range(24):
        if epoch in (15,21):opt.param_groups[0]['lr']*=.3
        losses=[]
        for i in ids[torch.randperm(len(ids),device='cuda')].split(2048):
            y,score=net(x[i])
            cost=((y-gt[i,None]).norm(dim=-1)*weight).sum(-1)
            best,j=cost.min(1)
            gain=(base[i]-best.detach()).clamp(0,8)
            target=F.one_hot(j,4)*gain[:,None]/8
            cls=F.binary_cross_entropy_with_logits(score,target)
            loss=(best*hard[i]).mean()+2*cls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        if epoch%5==0 or epoch==23:print(epoch,float(torch.stack(losses).mean()))
    torch.save(net.state_dict(),dest/('plan.pt' if condition else 'blind.pt'))

def main():
    from independent import read
    dest.mkdir(exist_ok=True)
    t,v=read(247,True)
    _,offset=frozen()
    parts=[]
    for i in torch.arange(len(t['gt']),device='cuda').split(4096):
        y=t['native'][i,:,9::10]+offset(t['features'][i],t['agent'][i]).reshape(-1,6,8,2)
        w=y.new_tensor([.1,.1,.1,.175,.175,.35/3,.35/3,.35/3+.10])
        parts.append(((y-t['gt'][i,None,9::10]).norm(dim=-1)*w).sum(-1).amin(1))
    base=torch.cat(parts)
    for condition in (True,False):fit(t,base,condition)
if __name__=='__main__':main()
