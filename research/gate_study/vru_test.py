"""Fixed validation selection. Paired factual test, CPU reference features."""
from functools import partial
import json,hashlib
import numpy as np
import torch
from heldout import root,model,feature_matrix,batch
from joint import trained,basis,dest as old_dir,expand
from vru_infer import Routed,dest
from joint_fast import select
from novel_eval import protected
from mode_coverage import classify
from extract import errors

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    assert len(set(ids))==31500
    net,generate=Routed(),trained('motion')
    mat=basis()
    rows=[]
    for count,skip,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,cur,plan,s,u=d
        f=feature_matrix(n,p,o,y,t,cur,plan).cuda()
        a=a.cuda()
        net.prepare(t)
        z,l=net(f,a)
        prob=l.softmax(1)
        decoded=n.cuda()+expand(z,mat)
        ctrl,q=generate(f,a)
        q=q.masked_fill(q.softmax(1)<.08,-torch.inf)
        pred,active=protected(decoded,prob,ctrl,q,mat,3.)
        fast=select(decoded,prob,ctrl,q,mat,3.)
        assert torch.equal(fast,pred)
        assert torch.isfinite(pred).all()
        err=errors(pred,prob,g.cuda(),v.cuda()).cpu()
        rows.append((s,u,t,pred.cpu(),g,v,err,active.cpu()))
    s,u,t,pred,g,v,err,active=[torch.cat(x).numpy() for x in zip(*rows)]
    prev=np.load(model/'heldout_errors.npz')
    old=np.load(model/'modes_test.npz')
    for k,x in zip(('scene','uid','types','gt','valid'),(s,u,t,g,v)):
        np.testing.assert_array_equal(old[k],x)
    np.testing.assert_array_equal(prev['scene'],s)
    assert len(u)==41060
    prior=np.load(old_dir/'test_errors.npz')
    np.testing.assert_array_equal(prior['uid'],u)
    np.testing.assert_array_equal(prior['scene'],s)
    base=prior['new']
    m=(t==1)[:,None]&np.isfinite(base)
    np.testing.assert_allclose(err[m],base[m],atol=1e-5,rtol=1e-5)
    err[~np.isfinite(base)]=np.nan
    assert np.array_equal(np.isfinite(err),np.isfinite(base))
    full=v.all(1)
    def flags(y,turn,lat,stop):
        x=y[full]
        hit=classify(x,turn,lat,stop)==classify(g[full],turn,lat,stop)[:,None]
        dist=np.linalg.norm(x-g[full,None],axis=-1)
        near=(dist.mean(2)<=2)&(dist[:,:,-1]<=4)
        return np.stack([hit.any(1),near.any(1),(hit&near).any(1)],1)
    report={'limit':3.,'cut':.08,'n':len(s),'full':int(full.sum()),'active':int(active.sum()),
            'weights':{k:hashlib.sha256((dest/(k+'.pt')).read_bytes()).hexdigest() for k in ['typed']}}
    for args in [(35,3,2)]:
        b,c=prior['new_flags'],flags(pred,*args)
        np.testing.assert_array_equal(b[t[full]==1],c[t[full]==1])
        report[str(args)]=dict(base=b.sum(0).tolist(),new=c.sum(0).tolist(),
            gain=(~b&c).sum(0).tolist(),loss=(b&~c).sum(0).tolist(),close=int((~b[:,0]&c[:,2]).sum()))
    np.savez(dest/'test_errors.npz',scene=s,uid=u,types=t,base=base,new=err,full=full,old_flags=b,new_flags=c)
    names=[k+str(h) for h in (3,5,8) for k in ('ADE','FDE','minADE','minFDE')]+['ADE3_5','ADE5_8']
    for group,m in [('all',t>0),('vehicle',t==1),('pedestrian',t==2),('cyclist',t==3)]:
        report[group]={k:[float(np.nanmean(a[m,i],dtype=float)) for a in (base,err)] for i,k in enumerate(names)}
        both=m[full]
        report[group+'_coverage']=[b[both].sum(0).tolist(),c[both].sum(0).tolist()]
    (dest/'test.json').write_text(json.dumps(report,indent=2))
    print(report['all'],report['(35, 3, 2)'])
if __name__=='__main__':main()
