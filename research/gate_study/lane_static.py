"""Amortize a lane-based correction over all plans. No conditioning on vehicle futures."""
import torch,json
from torch import nn
from lane_model import trained,weights,dest,expand,dataset,basis,load,context,protected,shape
from joint_fast import select

class Static(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(34,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,16))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,n,prior,speed,p):
        y=n[:,:,9::10]
        valid=prior.abs().amax((2,3))>0
        feat=torch.cat([prior.flatten(2)/2,y.flatten(2)/30,speed[:,None,None].expand(-1,6,1)/10,p[:,:,None]],-1)
        z=self.net(feat).reshape_as(y)
        return z*valid[:,:,None,None]

@torch.no_grad()
def pack(split):
    d=dataset(split)
    f,a=d['features'],d['agent']
    n=d['native']
    mat=basis()
    delta,logits=trained('joint')(f,a)
    y=n+expand(delta,mat)
    p=logits.softmax(1)
    ctrl,s=trained('motion')(f,a)
    scores=s.masked_fill(s.softmax(1)<.08,-torch.inf)
    pre=context(n,d['lanes'],d['length'])
    d.update(x=(n,pre,d['speed'],f[:,:,0].exp()),y=y,p=p,ctrl=ctrl,scores=scores)
    return d

def train():
    d=pack('train')
    mat=basis()
    torch.manual_seed(3407)
    ids=((d['scene']%10!=0)&d['valid'].all(1)).nonzero().flatten()
    w=weights(d['valid'])
    for ablate in (False,True):
        torch.manual_seed(3407)
        net=Static().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
        x=list(d['x'])
        if ablate:x[1]=(x[1].abs().amax((2,3),keepdim=True)>0).float().expand_as(x[1])
        for epoch in range(14):
            if epoch==10:opt.param_groups[0]['lr']*=.2
            for i in ids[torch.randperm(len(ids),device='cuda')].split(1024):
                z=net(*(q[i] for q in x))
                y=d['y'][i]+expand(z,mat)
                cost=((y-d['gt'][i,None]).norm(dim=-1)*w[i,None]).sum(-1)
                loss=cost.amin(1).mean()+.5*cost.gather(1,d['p'][i].argmax(1,keepdim=True)).mean()+.02*z.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward();opt.step()
        torch.save(net.state_dict(),dest/('ablate.pt' if ablate else 'static.pt'))

@torch.inference_mode()
def evaluate():
    result={}
    d=pack('val')
    mat=basis()
    for ablate in (True,False):
        net=Static().cuda()
        net.load_state_dict(load(dest/('ablate.pt' if ablate else 'static.pt')))
        x=list(d['x'])
        if ablate:x[1]=(x[1].abs().amax((2,3),keepdim=True)>0).float().expand_as(x[1])
        z=net(*x)
        for start in (0,5):
            z[:,:,:start]=0
            v=d['valid']
            full=v.all(1)
            gt=d['gt']
            for alpha in (0.,.5,1.):
                y=d['y']+expand(z*alpha,mat)
                pred,_=protected(y,d['p'],d['ctrl'],d['scores'],mat,3.)
                assert torch.equal(pred,select(y,d['p'],d['ctrl'],d['scores'],mat,3.))
                err=(pred-gt[:,None]).norm(dim=-1)
                top=err[torch.arange(len(y),device=y.device),d['p'].argmax(1)]
                m={}
                for h in [30,50,80]:
                    mask=v[:,:h]
                    ade=(err[:,:,:h]*mask[:,None]).sum(-1)/mask.sum(1,keepdim=True).clamp_min(1)
                    m[f'ADE{h//10}']=float(ade.gather(1,d['p'].argmax(1,keepdim=True))[mask.any(1)].mean())
                    m[f'minADE{h//10}']=float(ade[mask.any(1)].amin(-1).mean())
                    m[f'FDE{h//10}']=float(top[mask[:,-1],h-1].mean())
                    m[f'minFDE{h//10}']=float(err[mask[:,-1],:,h-1].amin(-1).mean())
                hit=shape(pred)==shape(gt[:,None])
                geo=(err.mean(2)<=2)&(err[:,:,-1]<=4)
                m.update(coverage=int((hit.any(1)&full).sum()),geo=int((geo.any(1)&full).sum()),joint=int(((geo&hit).any(1)&full).sum()))
                result[f'{ablate}_{start}_{alpha}']=m
                print(ablate,start,alpha,*[round(m[k],5) for k in ('ADE3','ADE5','ADE8','FDE8','minADE8','minFDE8','coverage','geo','joint')],flush=True)
    (dest/'static.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    train()
    evaluate()
