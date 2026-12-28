"""Estimate addition utility and slot removal cost on separate training scenes."""
from progress_head import *
from extract import errors

def gate_inputs(y,p,z,l):
    old=shape(y)
    new=shape(z)
    same=(old[:,:,None]==old[:,None])
    eye=torch.eye(6,device=p.device,dtype=torch.bool)
    dup=same&(p[:,:,None]<p[:,None])&(p[:,:,None]<.1)
    novel=(new[:,:,None]!=old[:,None]).all(2)
    u=y[:,:,9::10].flatten(2)
    w=z[:,:,9::10].flatten(2)
    dist=torch.cdist(u,u)/8**.5
    gap=dist.masked_fill(~dup,torch.inf).amin(2)
    close=torch.cdist(w,u)/8**.5
    def feats(t,r,score,flag):
        return torch.cat([t/30,r.sort(2).values.clamp_max(30)/5,
                          score[:,:,None],flag.float()[:,:,None]],2)
    return (feats(w,close,l.sigmoid(),novel),
            feats(u,dist.masked_fill(eye,30),p,gap.clamp_max(10)),gap,novel)

def hits(y,g):
    r=(y-g[:,None]).norm(dim=-1)
    beh=shape(y)==shape(g[:,None])
    geo=(r.mean(-1)<=2)&(r[:,:,-1]<=4)
    return torch.stack([beh,geo,beh&geo],2)

def costs(y,g):
    r=(y-g[:,None]).norm(dim=-1)
    joint=hits(y,g)[:,:,2]
    return torch.stack([r[:,:,30:50].mean(-1),r.mean(-1),r[:,:,-1]*.35,3*(~joint).float()],2)

def mlp():
    return nn.Sequential(nn.Linear(24,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.add=mlp()
        self.remove=mlp()
    def forward(self,a,r):
        return self.add(a).squeeze(2).sigmoid(),self.remove(r).squeeze(2).sigmoid()

def fit_gate(gate,data,train):
    a,r,gap,novel=data['inputs']
    g=data['gt']
    c=costs(data['y'],g)
    alt=costs(data['z'],g)
    best=c.amin(1,keepdim=True)
    gain=(best-alt).clamp(0,3).mean(2)/3
    loss=(c.topk(2,dim=1,largest=False).values[:,1:2]-c).clamp(0,3).mean(2)/3
    ok=data['l'].isfinite()
    opt=torch.optim.AdamW(gate.parameters(),lr=.004,fused=True)
    for epoch in range(24):
        if epoch==18:opt.param_groups[0]['lr']*=.25
        for i in train[torch.randperm(len(train),device='cuda')].split(512):
            ax,rx=gate(a[i],r[i])
            err=(F.binary_cross_entropy(ax,gain[i],reduction='none')*ok[i]).mean()
            err+=F.binary_cross_entropy(rx,loss[i])
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
    torch.save(gate.state_dict(),out/'gate.pt')

@torch.no_grad()
def make(split):
    d=dataset(split)
    if split=='train':
        keep=(d['scene']%10<3)&d['valid'].all(1)
        d={k:v[keep] for k,v in d.items()}
    b=prep(d)
    z,l=proposals(d,trained())
    y,p=b['y'],b['p']
    return dict(y=y,p=p,z=z,l=l,inputs=gate_inputs(y,p,z,l),gt=d['gt'],v=d['valid'],scene=d['scene'])

def rank(gate,inp,l,novel_only):
    a,r,gap,novel=inp
    gain,loss=gate(a,r)
    ok=l.isfinite()&novel if novel_only else l.isfinite()
    value,pick=gain.masked_fill(~ok,-torch.inf).max(1)
    cost,slot=loss.masked_fill(gap>3,torch.inf).min(1)
    ratio=torch.where(cost.isfinite()&value.isfinite(),value/cost.clamp(1e-7,1),-torch.inf)
    return ratio,pick,slot

def replace(y,z,ratio,pick,slot,cut):
    rows=torch.arange(len(y),device=y.device)
    use=ratio>=cut
    mask=(slot[:,None]==torch.arange(6,device=y.device))&use[:,None]
    return torch.where(mask[:,:,None,None],z[rows,pick,None],y),use

def summarize(y,p,g,v,ref):
    full=v.all(1)
    flags=hits(y,g).any(1)
    e=errors(y,p,g,v)
    for j,h in enumerate([30,50,80]):
        for k in range(4):
            ok=v[:,h-1] if k%2 else v[:,:h].any(1)
            e[~ok,4*j+k]=torch.nan
    e[~v[:,30:50].any(1),12]=torch.nan
    e[~v[:,50:].any(1),13]=torch.nan
    return dict(err=e.double().nanmean(0).tolist(),counts=flags[full].sum(0).tolist(),
        gains=(flags[full]&~ref[full]).sum(0).tolist(),lost=(~flags[full]&ref[full]).sum(0).tolist(),
        recovered=int((flags[:,2]&full&~ref[:,0]).sum()))

@torch.no_grad()
def evaluate(gate,d,choices=None):
    y,p,z,l,g,v=[d[k] for k in ['y','p','z','l','gt','v']]
    old=hits(y,g).any(1)
    full=v.all(1)
    base=summarize(y,p,g,v,old)
    output={'base':base}
    novel=d['inputs'][3]
    new=hits(z,g)
    def aux(name,mask):
        h=(new&mask[:,:,None]).any(1)
        output[name]=dict(targets=int((mask.any(1)&full).sum()),gains=(h[full]&~old[full]).sum(0).tolist(),
                          recovered=int((h[:,2]&~old[:,0]&full).sum()))
    aux('pool',l.isfinite())
    aux('novel_pool',novel&l.isfinite())
    aux('one',novel&l.isfinite()&F.one_hot(l.masked_fill(~novel,-torch.inf).argmax(1),18).bool())
    selected={}
    for name,only in [('novel',True),('any',False)]:
        ratio,pick,slot=rank(gate,d['inputs'],l,only)
        aux(name+'_gate_one',l.isfinite()&F.one_hot(pick,18).bool()&(novel if only else True))
        best=-float('inf')
        for cut in ([choices[name]] if choices else [0.,.25,.5,1.,2.,4.,8.,16.,32.,64.,128.,256.]):
            pred,use=replace(y,z,ratio,pick,slot,cut)
            assert torch.equal(pred[torch.arange(len(p)),p.argmax(1)],y[torch.arange(len(p)),p.argmax(1)])
            if only:assert (hits(pred,g).any(1)[:,0]|~old[:,0]).all()
            res=summarize(pred,p,g,v,old)
            res['changes']=int(use.sum())
            delta=[b-a for a,b in zip(res['err'],base['err'])]
            utility=sum(delta[k]*w for k,w in [(2,.3),(6,.35),(10,.35),(11,.12)])
            utility+=(res['counts'][2]-base['counts'][2]+.15*(res['counts'][0]-base['counts'][0]))/len(y)
            res['utility']=utility
            output[name+str(cut)]=res
            if utility>best:best,selected[name]=utility,cut
    return output,selected

def main():
    torch.manual_seed(3407)
    gate=Gate().cuda()
    d=make('train')
    mask=(d['scene']%10!=0)
    print('gate and tune',int(mask.sum()),int((~mask).sum()),flush=True)
    fit_gate(gate,d,mask.nonzero().flatten())
    tune={k:v[~mask] if k!='inputs' else tuple(u[~mask] for u in v) for k,v in d.items()}
    report,choices=evaluate(gate,tune)
    (out/'tune.json').write_text(json.dumps(dict(rows=report,choices=choices),indent=2))
    print(choices,flush=True)
    del d,tune
    report,_=evaluate(gate,make('val'),choices)
    (out/'val.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':main()
