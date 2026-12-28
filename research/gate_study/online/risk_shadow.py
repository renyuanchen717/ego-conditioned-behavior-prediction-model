"""Read-only per-candidate diagnostics. The planner still receives A4 Top-1."""
import os,json,hashlib
from pathlib import Path
import torch
from joint import trained,basis,expand,dest,load
from joint_fast import shared,select
from risk_score import RiskScore
from interaction_k12.frames import to_local

class Shadow:
    def __init__(self,base):
        folder=dest.parent/'six_v1'
        config=json.loads((folder/'risk_v1/frozen.json').read_text())
        for path in [folder/'selected.pt',dest/'joint.pt',dest/'motion.pt']:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==config['weights'][path.name]
        state=load(folder/'selected.pt')
        n,m=trained('joint'),trained('motion')
        n.load_state_dict(state['joint'])
        m.load_state_dict(state['motion'])
        self.pairs=[(base,trained('motion')),(n,m)]
        self.score=[RiskScore(config,k) for k in ['A4','A5']]
        self.mat=basis()
        self.path=Path(os.environ['VE_OUTPUT'])/'shadow.jsonl'

    @torch.inference_mode()
    def run(self,x,current,plans,top):
        a=len(x['native'])
        values=[]
        for start in range(0,len(plans),128):
            block=plans[start:start+128]
            f=shared(x,current,block)
            agent=x['agent_features'].expand(len(block),-1,-1).flatten(0,1)
            ego=to_local(block[:,None],x['origin'][None,:,None],x['yaw'][None,:,None])
            out=[]
            for j,(net,motion) in enumerate(self.pairs):
                z,l=net(f,agent)
                p=l.softmax(1)
                y=x['native'][None]+expand(z,self.mat).view(len(block),a,6,80,2)
                c,s=motion(f,agent)
                result=select(y.flatten(0,1),p,c,s.masked_fill(s.softmax(1)<.08,-torch.inf),self.mat,3.)
                if not j:
                    pick=result[torch.arange(len(p),device=p.device),p.argmax(1)]
                    torch.testing.assert_close(pick.view(len(block),a,80,2),top[start:start+len(block)],atol=5e-5,rtol=1e-4)
                risk=self.score[j](result.view(len(block),a,6,80,2),p.view(len(block),a,6),ego)
                out.append(risk.amax(1))
            values.append(torch.stack(out,1))
        self.values=torch.cat(values).cpu().numpy()
        assert self.values.min()>=0 and self.values.max()<=1

    def record(self,planner,scores):
        import numpy as np
        r=self.values[planner.inverse]
        assert len(r)==len(scores)
        old=planner.choose(scores.copy())
        row=dict(step=int(planner.iteration),plans=len(r),compact=len(self.values),before=int(old))
        for name,values in zip(('A4','A5'),r.transpose(1,0,2)):
            # Diagnostic only. No change to the score array or published trajectory.
            ix=planner.choose(scores*(1-.05*values[:,1]))
            row[name]=dict(mid=float(values[old,0]),late=float(values[old,1]),other=int(ix),
                           other_late=float(values[ix,1]),spread=float(np.ptp(values[:,1])))
        with self.path.open('a') as stream:print(json.dumps(row),file=stream)
