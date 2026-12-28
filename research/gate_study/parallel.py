"""Frozen-input multi-plan timing. The planner does not import this research prototype."""
import json
import statistics
import time
from collections import Counter
from contextlib import contextmanager
import torch
from audit import load,out,root
from erd6.model import ERD6, INPUT_KEYS
from multiplan import feature_matrix
from residual import ModeHead, interpolate
from study import Gate

class Predictor(torch.nn.Module):
    def __init__(self,path,gate_path):
        super().__init__()
        self.rank=ModeHead(1)
        self.offset=ModeHead(16)
        self.gate=Gate()
        self.rank.load_state_dict(load(path/'rank.pt'))
        self.offset.load_state_dict(load(path/'offset.pt'))
        ck=load(gate_path/'G5.pt')
        self.gate.load_state_dict(ck['model'])
        self.cut=ck['cuts']['0.7']
        # Precompute the exact linear interpolation basis once for inference.
        knots=torch.eye(8)[:,None]
        basis=torch.nn.functional.interpolate(torch.nn.functional.pad(knots,(1,0)),size=81,mode='linear',align_corners=True)
        self.register_buffer('basis',basis[:,0,1:].contiguous())
        self.register_buffer('weights',torch.tensor([.30,.35,.35]))

    def forward(self,x,plans,idx,residual=True,route=True):
        """Return trajectories, probabilities and branch selections for all targets."""
        p,a=len(plans),len(idx)
        prior=x['native_prob'][idx].expand(p,-1,-1)
        native=x['native'][idx].expand(p,-1,-1,-1,-1)
        if not p or not a:
            return native,prior,prior.new_zeros(p,a,dtype=torch.bool)
        def expand(key):
            y=x[key][idx]
            return y.expand(p,*y.shape).flatten(0,1)
        f=feature_matrix(native.flatten(0,1),prior.flatten(0,1),expand('origin'),expand('yaw'),
                         expand('types'),x['ego_current'].expand(p*a,-1),
                         plans[:,None].expand(-1,a,-1,-1).flatten(0,1))
        agent=expand('agent_features')
        if route:
            score=self.gate(f,agent,f.new_zeros(p*a,3))@self.weights
            active=(score.view(p,a)>=self.cut)&x['history_mask'][idx].all(-1)
        else:
            active=prior.new_ones(p,a,dtype=torch.bool)
        logits=f[:,:,0]+self.rank(f,agent).squeeze(-1)
        prob=torch.where(active[...,None],logits.view(p,a,6).softmax(-1),prior)
        if residual:
            ctrl=self.offset(f,agent).reshape(-1,8,2)
            delta=(ctrl.transpose(1,2).contiguous()@self.basis).transpose(-1,-2).reshape_as(native)
            native=native+delta*active[...,None,None,None]
        return native,prob,active

@contextmanager
def cached(model,x):
    orig=model.context.forward
    cache=orig({k:v[None] for k,v in x.items() if k in INPUT_KEYS})
    def context(inputs):
        return tuple(t.expand(len(inputs['ego_plan']),*t.shape[1:]) for t in cache)
    model.context.forward=context
    try:
        yield
    finally:
        model.context.forward=orig

def reference(model,x,plans,idx):
    rows=[]
    for block in plans.split(16):
        inputs={k:x[k].expand(len(block),*x[k].shape) for k in INPUT_KEYS}
        inputs['ego_plan']=block
        y=model(inputs)
        rows.append((y['new'][:,idx],y['probability'][:,idx]))
    return tuple(torch.cat(q) for q in zip(*rows))

def time_ms(fn,reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(reps):
        start=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(1000*(time.perf_counter()-start))
    return dict(median=statistics.median(samples),p95=float(torch.tensor(samples).quantile(.95)))

@torch.inference_mode()
def run():
    path=out/'residual_247'
    gpath=out/'independent_247'
    net=Predictor(path,gpath).eval().cuda()
    ck=load(root/'run_30epochs/best.pt')
    base=ERD6(dict(ck['config'],use_plan=True)).eval().cuda()
    base.load_state_dict(ck['model'])
    counts=Counter(load(out/'val/000.pt')['scene'])
    rows=[]
    paired=load(gpath/'paired.pt')
    for lo,hi in [(8,12),(25,35),(55,75)]:
        s=next(k for k,v in counts.items() if lo<=v<=hi)
        raw=load(root/'features'/s[:2]/(s+'.pt'))
        x={k:raw[k].cuda() for k in INPUT_KEYS}
        idx=(x['native_valid']&(x['types']>=1)&(x['types']<=3)).nonzero().flatten()
        plan=x['ego_plan']
        plans=plan[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        y,p,g=net(x,plans,idx)
        assert torch.isfinite(y).all()
        check=torch.randn(64,6,16,device='cuda')
        fast=(check.reshape(-1,8,2).transpose(1,2).contiguous()@net.basis).transpose(-1,-2)
        torch.testing.assert_close(fast.reshape(64,6,80,2),interpolate(check),atol=2e-5,rtol=1e-4)
        full,probs,_=net(x,plans,idx,route=False)
        torch.testing.assert_close(full[g],y[g])
        torch.testing.assert_close(probs[g],p[g])
        torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]),atol=.00001,rtol=.00001)
        sel=(paired['scene']==int(s,16)%(2**63-1)).nonzero().flatten()
        ids=raw['agent_ids']
        cols=[idx.tolist().index(ids.index(int(paired['uid'][i]))) for i in sel]
        assert len(cols)>0 and torch.equal(g[0,cols].cpu(),paired['gates']['G5'][sel])
        for order in [torch.arange(575,-1,-1,device='cuda'),torch.tensor([1,0,1],device='cuda')]:
            for a,b in zip(net(x,plans[order],idx),(y,p,g)):
                torch.testing.assert_close(a,b[order],rtol=1e-4,atol=1e-4)
        when={}
        with cached(base,x):
            for n in (128,576):
                when[n]={}
                for k,fn in [('A1',lambda:net(x,plans[:n],idx,False)),
                             ('A2',lambda:net(x,plans[:n],idx)),
                             ('A2_all',lambda:net(x,plans[:n],idx,route=False)),
                             ('ERD6',lambda:reference(base,x,plans[:n],idx))]:
                    when[n][k]=time_ms(fn,10 if k=='ERD6' else 40)
        rows.append(dict(scene=s,targets=len(idx),context=len(raw['types']),ms=when))
        print(rows[-1],flush=True)
    (path/'timing.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
