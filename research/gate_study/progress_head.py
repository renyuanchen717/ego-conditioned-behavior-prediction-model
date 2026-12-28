"""Plan-conditioned monotone progress on directed lane paths. No test inputs."""
import torch,json
from torch import nn
from torch.nn import functional as F
from lane_model import dataset,prep,knots,basis,expand,shape,dest,load
out=dest/'progress'
out.mkdir(exist_ok=True)

def path_features(lanes,length,speed):
    return torch.cat([lanes[:,:,1:41:3].flatten(2)/30,length[...,None]/100,
                      speed[:,None,None].expand(-1,6,1)/10],-1)

class Progress(nn.Module):
    def __init__(self):
        super().__init__()
        self.static=nn.Sequential(nn.Linear(158,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,48))
        self.dynamic=nn.Sequential(nn.Linear(108,96),nn.SiLU(),nn.Linear(96,48))
        self.head=nn.Sequential(nn.SiLU(),nn.Linear(48,64),nn.SiLU(),nn.Linear(64,27))
    def cache(self,x,a):
        return self.static(torch.cat([x,a[:,None].expand(-1,6,-1)],2))
    def forward(self,c,f,velocity):
        h=self.dynamic(torch.cat([f.mean(1),f.amax(1)],1))
        u=self.head(c+h[:,None]).reshape(-1,6,3,9)
        # Reference speeds are a soft mixture of frozen native modes.
        step=F.softplus(velocity[:,None,None]+(velocity[:,None,None]*.6+2)*u[...,1:])
        return step.cumsum(-1),u[...,0]

def reference(n,p):
    y=n[:,:,9::10]
    speed=torch.diff(y,dim=2,prepend=torch.zeros_like(y[:,:,:1])).norm(dim=-1)
    return (speed*p[:,:,None]).sum(1)

def inputs(d):
    return (path_features(d['lanes'],d['length'],d['speed']),d['agent'],d['features'],
            reference(d['native'],d['features'][:,:,0].exp()))

def project(lanes,arc):
    return knots(lanes,arc.flatten(2)).reshape(len(arc),-1,8,2)

def fit(blind=False):
    torch.manual_seed(3407)
    d=dataset('train')
    ids=((d['scene']%10>=3)&d['valid'].all(1)).nonzero().flatten()
    x,a,f,v=inputs(d)
    if blind:f=F.pad(f[:,:,:22],(0,32))
    net=Progress().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
    gt=d['gt'][:,9::10]
    actual=torch.diff(gt,dim=1,prepend=torch.zeros_like(gt[:,:1])).norm(dim=-1).cumsum(1)
    at_gt=knots(d['lanes'],actual[:,None].expand(-1,6,-1))
    gap=(at_gt-gt[:,None]).norm(dim=-1).mean(-1)
    valid=(d['length']>0)&(d['length']>=actual[:,-1:]-1)
    match=torch.exp(-gap/1.5)*valid
    weight=gt.new_tensor([.08,.09,.13,.18,.17,.09,.10,.16])
    print('train',len(ids),flush=True)
    for epoch in range(32):
        if epoch in (21,28):opt.param_groups[0]['lr']*=.25
        losses=[]
        for i in ids[torch.randperm(len(ids),device='cuda')].split(1024):
            arc,l=net(net.cache(x[i],a[i]),f[i],v[i])
            err=((arc-actual[i,None,None]).abs()*weight).sum(-1)
            # Soft assignments by error, encouraging distinct speed profiles.
            win=err.detach().argmin(2)
            mask=F.one_hot(win,3).float()
            target=match[i,:,None]*mask
            reg=((mask+.025)*err*match[i,:,None]).sum()/match[i].sum().clamp_min(1)
            cls=F.binary_cross_entropy_with_logits(l,target,reduction='none')
            loss=reg+2*(cls*(d['length'][i,:,None]>0)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        if epoch%5==0: print(epoch,float(torch.stack(losses).mean()),flush=True)
    torch.save(net.state_dict(),out/('blind.pt' if blind else 'head.pt'))

def trained(blind=False):
    net=Progress().cuda().eval()
    net.load_state_dict(load(out/('blind.pt' if blind else 'head.pt')))
    return net

@torch.no_grad()
def proposals(d,net):
    x,a,f,v=inputs(d)
    arc,l=net(net.cache(x,a),f,v)
    ok=(arc[...,7]<=d['length'][...,None])&(arc[...,7]>5)
    return expand(project(d['lanes'],arc),basis()),l.masked_fill(~ok,-torch.inf).flatten(1)

if __name__=='__main__':
    import sys
    fit('--blind' in sys.argv)
