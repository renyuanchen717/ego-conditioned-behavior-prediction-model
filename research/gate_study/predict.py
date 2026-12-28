"""Portable A2_all / A6 reference inference on precomputed NDPNet tensors."""
import os
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
WEIGHTS=REPO/'checkpoints/gate_study'
sys.path[:0]=[str(HERE),str(REPO/'src')]
from candidate_study.rank_features import feature_matrix
from online.head import ModeHead,interpolate
# The training modules resolve their output directories at import time.
_old=os.environ.setdefault('RAD_OUTPUT',str(REPO/'checkpoints')) if 'RAD_OUTPUT' not in os.environ else None
try:
    from joint import Joint,Motion,expand
    from novel_eval import protected
finally:
    if _old is not None:os.environ.pop('RAD_OUTPUT')

class Forecast(torch.nn.Module):
    def __init__(self,version,weights=WEIGHTS):
        super().__init__()
        def read(path):
            return torch.load(Path(weights)/path,map_location='cpu',weights_only=True)
        self.version=version
        if version=='A2_all':
            self.rank=ModeHead(1)
            self.offset=ModeHead(16)
            for name in ('rank','offset'):
                getattr(self,name).load_state_dict(read('residual_247/'+name+'.pt'))
        elif version=='A6':
            state=read('a6_v1/candidate.pt')
            if state['name']!='combined8':raise ValueError(state['name'])
            self.joint=Joint()
            self.motion=Motion()
            self.joint.load_state_dict(state['joint'])
            self.motion.load_state_dict(state['motion'])
            self.register_buffer('matrix',state['mat'])
        else:raise ValueError(version)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self,x,plans,chunk=128,top_only=False):
        """Return (positions, probabilities) or (top positions, selected mode indices)."""
        if plans.ndim!=3 or plans.shape[1:]!=(80,2) or not len(plans) or chunk<1:
            raise ValueError('Expected P x 80 x 2 plans and a positive chunk size')
        a=len(x['native'])
        if a==0:raise ValueError('No targets')
        rows=[]
        for block in plans.split(chunk):
            b=len(block)
            def repeat(key):
                v=x[key]
                return v[None].expand(b,*v.shape).flatten(0,1)
            n=repeat('native')
            agent=repeat('agent_features')
            f=feature_matrix(n,repeat('native_prob'),repeat('origin'),repeat('yaw'),
                repeat('types'),x['ego_current'].reshape(1,2).expand(b*a,2),
                block[:,None].expand(b,a,80,2).flatten(0,1))
            if self.version=='A2_all':
                y=n+interpolate(self.offset(f,agent))
                p=(f[:,:,0]+self.rank(f,agent).squeeze(-1)).softmax(1)
            else:
                z,l=self.joint(f,agent)
                p=l.softmax(1)
                y=n+expand(z,self.matrix)
                if not top_only:
                    ctrl,score=self.motion(f,agent)
                    score=score.masked_fill(score.softmax(1)<.08,-torch.inf)
                    y,_=protected(y,p,ctrl,score,self.matrix,3.)
            if top_only:
                p=p.argmax(1)
                y=y[torch.arange(b*a,device=y.device),p]
            rows.append((y.unflatten(0,(b,a)),p.unflatten(0,(b,a))))
        return tuple(torch.cat(items) for items in zip(*rows))

def smoke():
    torch.manual_seed(3407)
    a=3
    x=dict(native=torch.randn(a,6,80,2),native_prob=torch.randn(a,6).softmax(1),
           agent_features=torch.randn(a,128),types=torch.tensor([1,2,3]),
           origin=torch.randn(a,2),yaw=torch.randn(a),ego_current=torch.zeros(2))
    plans=torch.randn(5,80,2)
    for version in ('A2_all','A6'):
        net=Forecast(version)
        y,p=net(x,plans,chunk=2)
        assert y.shape==(5,3,6,80,2) and torch.isfinite(y).all()
        torch.testing.assert_close(p.sum(2),torch.ones(5,3))
        top,mode=net(x,plans,chunk=2,top_only=True)
        assert torch.equal(mode,p.argmax(-1))
        torch.testing.assert_close(top,y[torch.arange(5)[:,None],torch.arange(a),mode])
        print(version,'OK',tuple(y.shape),tuple(p.shape))
if __name__=='__main__':smoke()
