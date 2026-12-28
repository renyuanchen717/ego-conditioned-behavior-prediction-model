"""Measure additional second-mode alerts before safety overrides, without applying them."""
import json,torch,os
from pathlib import Path
from interaction_k12.frames import to_local

class Shadow:
    def __init__(self):
        self.stats=json.loads(Path(os.environ['SECOND_MODE_FIT']).read_text())['fit_vehicle']
        self.buffer=[]
    def collect(self,v,block,ctrl,logits,pick,rows,y,mat,a):
        prob=logits.softmax(1)
        prob.scatter_(1,pick[:,None],-1.)
        j=prob.argmax(1)
        z=ctrl[rows,j]
        second=v['native'][rows%a,j]+(z.transpose(1,2).contiguous()@mat).transpose(1,2)
        ego=to_local(block[:,None],v['origin'][None,:,None],v['yaw'][None,:,None]).reshape(-1,80,2)
        d1=(y-ego).square().sum(-1)<=16
        d2=(second-ego).square().sum(-1)<=16
        alerts=[]
        for l,h in [(0,30),(30,50),(50,80)]:
            active=prob[rows,j]>self.stats[f'{l}_{h}']['threshold']
            extra=active&~d1[:,l:h].any(-1)&d2[:,l:h].any(-1)
            alerts.append(extra.view(len(block),a).any(1))
        self.buffer.append(torch.stack(alerts,1))
    def record(self,planner,scores):
        import numpy as np
        active=torch.cat(self.buffer).cpu().numpy()[planner.inverse]
        assert len(active)==len(scores)
        win=planner.choose(scores.copy())
        row=dict(step=int(planner.iteration),winner=int(win),plans=len(scores))
        for name,x in zip(['early','mid','late'],active.T):
            other=planner.choose(scores.copy()*(1-.05*x))
            row[name]=[int(x.sum()),bool(x[win]),int(other),bool(x[other])]
        with (Path(os.environ['VE_OUTPUT'])/'second.jsonl').open('a') as f:print(json.dumps(row),file=f)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    def insert(fname,marker,code):
        path=root/fname
        text=path.read_text()
        assert text.count(marker)==1,marker
        path.write_text(text.replace(marker,code+marker))
    insert('optimized_forecast.py','        self.basis=state',"""        from second_shadow import Shadow
        self.shadow=Shadow()
""")
    insert('optimized_forecast.py','                parts=[decode',"""                self.shadow.buffer.clear()
""")
    insert('optimized_forecast.py','            return y.reshape',"""            if not reference:
                self.shadow.collect(v,block,ctrl,logits,pick,rows,y,self.basis,a)
""")
    insert('research_planner.py','        selected=self.choose(scores)',"""        if predictions is not None:
            self.forecast.shadow.record(self,scores)
""")
