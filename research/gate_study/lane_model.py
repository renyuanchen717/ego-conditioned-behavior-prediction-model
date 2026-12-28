"""Vehicle-only experimental conditioning on directed lane paths."""
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from joint import trained,basis,expand,weights,load
from independent import batches,out
from joint_eval import validation
from novel_eval import protected,shape
dest=out/'lanes_v1'

def dataset(split):
    keys=('scene','uid','native','gt','valid','features','agent')
    def keep(d):
        m=(d['typ']==1)&d['reactor']
        return {k:d[k][m] for k in keys}
    if split=='train':
        blocks=[keep(b) for b in batches('train',48)]
        d={k:torch.cat([b[k] for b in blocks]).cuda() for k in keys}
    else:d=keep(validation())
    a=np.load(dest/(split+'.npz'))
    lookup={(s,u):i for i,(s,u) in enumerate(zip(a['scene'],a['uid']))}
    order=[lookup[k] for k in zip(d['scene'].tolist(),d['uid'].tolist())]
    assert len(set(order))==len(order)==len(lookup)
    for key in ['lanes','length','speed']:d[key]=torch.from_numpy(a[key][order]).float().cuda()
    return d

def knots(path,arc):
    j=(arc*.5).clamp(0,80)
    lower=j.long().clamp_max(79)
    ix=lower.unsqueeze(-1).expand(-1,-1,-1,2)
    return torch.lerp(path.gather(2,ix),path.gather(2,ix+1),(j-lower).unsqueeze(-1))

def context(n,lanes,length):
    # Match a static lane path per original mode once, before plan expansion.
    y=n[:,:,9::10]
    arc=torch.diff(y,dim=2,prepend=torch.zeros_like(y[:,:,:1])).norm(dim=-1).cumsum(-1)
    rows=torch.arange(len(n),device=n.device)[:,None]
    parts=[]
    for i in range(6):
        d=arc[:,i:i+1].expand(-1,6,-1)
        points=knots(lanes,d)
        dist=(points-y[:,i:i+1]).norm(dim=-1).mean(2)
        dist=dist.masked_fill((length<d[:,:,-1])|(length==0),torch.inf)
        cost,pick=dist.min(1)
        chosen=points[rows[:,0],pick]
        parts.append(torch.where((cost<4)[:,None,None],chosen-y[:,i],0))
    return torch.stack(parts,1)

def candidates(y,p,lanes,length,speed):
    # Transfer selected ego-conditioned speed profile to each reachable lane.
    best=y[torch.arange(len(y),device=y.device),p.argmax(1),9::10]
    arc=torch.diff(best,dim=1,prepend=torch.zeros_like(best[:,:1])).norm(dim=-1).cumsum(1)
    path=knots(lanes,arc[:,None].expand(-1,6,-1))
    available=(length>=arc[:,7:])&(arc[:,7:]>5)
    gap=torch.cdist(path.flatten(2),y[:,:,9::10].flatten(2))/8**.5
    close=gap.amin(-1)
    prior=(torch.exp(-gap/3)*p[:,None]).sum(-1)
    x=torch.cat(((path-best[:,None]).flatten(2)/15,path.flatten(2)/30,
                 close[:,:,None]/5,prior[:,:,None],speed[:,None,None].expand(-1,6,1)/10),2)
    return path,available,x

class LaneNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.refine=nn.Sequential(nn.Linear(54+16,64),nn.SiLU(),nn.Linear(64,16))
        self.propose=nn.Sequential(nn.Linear(35+54,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,9))
    def correct(self,f,prior):
        raw=self.refine(torch.cat((f,prior.flatten(2)),2)).reshape_as(prior)
        return raw.tanh()*prior
    def generate(self,f,path,x):
        h=self.propose(torch.cat((x,f.mean(1)[:,None].expand(-1,6,-1)),2))
        # Bounded along-lane time correction in the approximate tangent direction.
        tangent=F.normalize(torch.diff(path,dim=2,prepend=torch.zeros_like(path[:,:,:1])),dim=-1)
        return path+2*tangent*h[:,:,1:].tanh().unsqueeze(-1),h[:,:,0]

@torch.no_grad()
def prep(d):
    mat=basis()
    f,a=d['features'],d['agent']
    z,l=trained('joint')(f,a)
    p=l.softmax(1)
    y=d['native']+expand(z,mat)
    ctrl,s=trained('motion')(f,a)
    y,_=protected(y,p,ctrl,s.masked_fill(s.softmax(1)<.08,-torch.inf),mat,3.)
    prior=context(d['native'],d['lanes'],d['length'])
    # Ignore mismatched original modes after A4's slot replacement.
    prior=prior*((y[:,:,9::10]-d['native'][:,:,9::10]-z).abs().amax((2,3))<.001)[:,:,None,None]
    path,valid,x=candidates(y,p,d['lanes'],d['length'],d['speed'])
    return dict(y=y,p=p,prior=prior,path=path,available=valid,x=x)

def train():
    torch.manual_seed(3407)
    d=dataset('train')
    b=prep(d)
    ids=((d['scene']%10!=0)&d['valid'].all(1)).nonzero().flatten()
    print(len(ids),flush=True)
    mat=basis()
    gt=d['gt']
    w=weights(d['valid'])
    label=shape(gt[:,None])
    target=shape(expand(b['path'],mat))==label
    net=LaneNet().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
    for epoch in range(20):
        if epoch==14:opt.param_groups[0]['lr']*=.25
        losses=[]
        for i in ids[torch.randperm(len(ids),device='cuda')].split(1024):
            f=d['features'][i]
            ref=b['y'][i]+expand(net.correct(f,b['prior'][i]),mat)
            cost=((ref-gt[i,None]).norm(dim=-1)*w[i,None]).sum(-1)
            top=b['p'][i].argmax(1)
            pred,logit=net.generate(f,b['path'][i],b['x'][i])
            err=(expand(pred,mat)-gt[i,None]).norm(dim=-1)
            geo=err.mean(-1)+.25*err[:,:,-1]
            positive=target[i]&(geo.detach()<5)
            ok=b['available'][i]
            cls=F.binary_cross_entropy_with_logits(logit,positive.float(),reduction='none')
            aux=((cls+.15*positive*geo)*ok).sum()/ok.sum().clamp_min(1)
            loss=cost.amin(1).mean()+.6*cost.gather(1,top[:,None]).mean()+aux
            opt.zero_grad(set_to_none=True)
            loss.backward();opt.step()
            losses.append(loss.detach())
        if epoch%5==0 or epoch==19:print(epoch,float(torch.stack(losses).mean()),flush=True)
    torch.save(net.state_dict(),dest/'lane.pt')
if __name__=='__main__':train()
