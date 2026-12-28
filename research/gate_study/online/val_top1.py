"""Offline comparison of fixed planner heads for all interaction reactors on validation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from heldout import root,torch,json,batch,feature_matrix,interpolate
from vru_infer import Routed
from interaction_k12.frames import to_local
from functools import partial
import numpy as np

def metrics(y,g,v,e):
    error=(y-g).norm(dim=-1)
    truth=(g-e).norm(dim=-1)
    forecast=(y-e).norm(dim=-1)
    report={'n':len(g)}
    for l,h in [(0,30),(30,50),(50,80),(0,80)]:
        ok=v[:,l:h]
        d=(error[:,l:h]*ok).sum(1)/ok.sum(1).clamp_min(1)
        valid=v.all(1)&~(truth[:,:l]<=4).any(1)
        near=(truth[:,l:h]<=4).any(1)
        alarm=(forecast[:,l:h]<=4).any(1)
        report[f'{l}_{h}']=dict(ade=float(d[ok.any(1)].double().mean()),positive=int((valid&near).sum()),
            negative=int((valid&~near).sum()),miss=int((valid&near&~alarm).sum()),fp=int((valid&~near&alarm).sum()))
    return report

@torch.inference_mode()
def main():
    ids=[json.loads(l)['scene'] for l in (root/'val.jsonl').open()]
    routed=Routed()
    data=[]
    for _,_,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=8,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,c,plan,s,u=d
        f=feature_matrix(n,p,o,y,t,c,plan).cuda()
        a=a.cuda()
        def top(traj,prob):
            return traj[torch.arange(len(n)),prob.argmax(1).cpu()]
        routed.prepare(t)
        z,l=routed(f,a)
        typed=top(n+interpolate(z).cpu(),l.softmax(1))
        a2=top(n+interpolate(routed.offset(f,a)).cpu(),(routed.rank(f,a).squeeze(-1)+f[:,:,0]).softmax(1))
        data.append((s,u,t,g,v,to_local(plan,o[:,None],y[:,None]),top(n,p),a2,typed))
    s,u,t,g,v,e,native,a2,typed=[torch.cat(x) for x in zip(*data)]
    base=root/'gate_study/a6_v1/val'
    for name,x in [('scene',s),('uid',u),('typ',t),('gt',g),('valid',v)]:
        np.testing.assert_array_equal(np.load(base/(name+'.npy')),x.numpy())
    a6=torch.tensor(np.load(base/'six.npy',mmap_mode='r')[:,0])
    r={}
    for name,mask in [('vehicle',t==1),('pedestrian',t==2),('cyclist',t==3),('all',t>0)]:
        r[name]={}
        for method,x in [('native',native),('A2',a2),('A6',a6),('A4_typed',typed)]:
            r[name][method]=metrics(x[mask],g[mask],v[mask],e[mask])
    (Path(__file__).resolve().parents[4]/'A576work/planner_comparison_v1/val_top1.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
