"""Post-hoc validation diagnostic only. No new test selection."""
import json,torch
from joint_eval import validation
from joint import trained,expand,basis,dest
from novel import frozen
from novel_eval import protected,shape

@torch.inference_mode()
def run():
    d=validation()
    f,a,g,v=d['features'],d['agent'],d['gt'],d['valid']
    mat=basis()
    rank,offset=frozen()
    y=d['native']+expand(offset(f,a).reshape(-1,6,8,2),mat)
    p=(f[:,:,0]+rank(f,a).squeeze(-1)).softmax(1)
    z,l=trained('joint')(f,a)
    new=d['native']+expand(z,mat)
    ctrl,s=trained('motion')(f,a)
    q=l.softmax(1)
    new,_=protected(new,q,ctrl,s.masked_fill(s.softmax(1)<.08,-torch.inf),mat,3.)
    veh=d['typ']==1
    result={}
    for label,pred,probs in [('A2',y,p),('joint',new,q),('mixed',torch.where(veh[:,None,None,None],new,y),torch.where(veh[:,None],q,p))]:
        r={}
        top=pred[torch.arange(len(g),device=g.device),probs.argmax(1)]
        e=(top-g).norm(dim=-1)
        covered=(shape(pred)==shape(g[:,None])).any(1)
        for typ in [0,1,2,3]:
            m=d['reactor']&((d['typ']==typ) if typ else True)
            metrics=dict(n=int(m.sum()),covered=int((covered&m&v.all(1)).sum()))
            for h in (30,50,80):
                valid=v[:,:h]
                ade=(e[:,:h]*valid).sum(1)/valid.sum(1).clamp_min(1)
                metrics['ADE'+str(h//10)]=float(ade[m&valid.any(1)].mean())
                metrics['FDE'+str(h//10)]=float(e[m&valid[:,-1],h-1].mean())
            r[typ]=metrics
        result[label]=r
    (dest/'classes_val.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
