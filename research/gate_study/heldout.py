"""Frozen A2_all vs native NDPNet on the entire WOMD_interaction test manifest."""
import hashlib,json,sys
from collections import Counter
import numpy as np
import torch
from audit import root,out,load
from online.head import ModeHead,interpolate
sys.path.append(str(root/'candidate_study'))
from rank_features import feature_matrix

model=out/'residual_247'
keys=['native','native_prob','origin','yaw','types','agent_features','gt','future_valid']
def batch(rows,include_ids=False):
    data=[]
    skip=Counter()
    for s in rows:
        x=load(root/'features'/s[:2]/(s+'.pt'))
        if 'reason' in x:
            skip[str(x['reason'])]+=1
            continue
        assert x['scene_id']==s
        m=x['reactor_mask']
        assert x['native_valid'][m].all()
        n=int(m.sum())
        data.append([x[k][m] for k in keys]+[x['ego_current'].expand(n,-1),x['ego_plan'].expand(n,-1,-1),torch.full((n,),int(s,16),dtype=torch.uint64)])
        if include_ids:
            data[-1].append(torch.tensor([int(uid) for uid,keep in zip(x['agent_ids'],m.tolist()) if keep]))
    return len(data),skip,[torch.cat(z) for z in zip(*data)]

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rank,offset=ModeHead(1),ModeHead(16)
    hashes={}
    for name,net in [('rank',rank),('offset',offset)]:
        p=model/(name+'.pt')
        net.load_state_dict(load(p))
        net.eval()
        hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    assert len(set(ids))==len(ids)==31500
    for split in ['train','val']:
        assert set(ids).isdisjoint(json.loads(l)['scene'] for l in (root/(split+'.jsonl')).open())
    scenes=0
    skipped=Counter()
    parts=[]
    for i,(count,skip,data) in enumerate(torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=batch)):
        scenes+=count
        skipped.update(skip)
        n,p,o,y,t,a,gt,v,cur,plan,s=data
        f=feature_matrix(n,p,o,y,t,cur,plan)
        pred=n+interpolate(offset(f,a))
        q=(f[:,:,0]+rank(f,a).squeeze(-1)).softmax(1)
        def err(mu,w):
            d=(mu-gt[:,None]).norm(dim=-1)
            top=d[torch.arange(len(d)),w.argmax(1)]
            def avg(z,mask):
                return ((z*mask).sum(-1)/mask.sum(-1).clamp_min(1)).masked_fill(~mask.any(-1),torch.nan)
            cols=[]
            for h in [30,50,80]:
                mask=v[:,:h]
                cols.extend([avg(top[:,:h],mask),top[:,h-1].masked_fill(~mask[:,-1],torch.nan),
                             avg(d[:,:,:h],mask[:,None]).amin(1),d[:,:,h-1].amin(1).masked_fill(~mask[:,-1],torch.nan)])
            cols.extend(avg(top[:,i:j],v[:,i:j]) for i,j in [(30,50),(50,80)])
            return torch.stack(cols,1)
        assert torch.isfinite(pred).all() and torch.isfinite(q).all()
        parts.append((s,t,err(n,p),err(pred,q)))
        if i%20==0:print(i,scenes)
    s,t,b,c=[torch.cat(x).numpy() for x in zip(*parts)]
    np.savez(model/'heldout_errors.npz',scene=s,types=t,baseline=b,a2=c)
    print(scenes,len(t),skipped)
    report(s,t,b,c,scenes,skipped,hashes)

def report(s,t,b,c,scenes,skipped,hashes):
    ref=json.loads((root/'test_m2i_vp_vc/metrics.json').read_text())
    assert scenes==ref['scenes'] and len(t)==ref['reactors']
    names=[f'{h}s/{k}' for h in (3,5,8) for k in ('top1ADE','top1FDE','minADE','minFDE')]+['3-5s/ADE','5-8s/ADE']
    result=dict(scenes=scenes,skipped=skipped,weights=hashes,reactors=len(t))
    for group,mask in [('micro',t>0)]+[(f'class_{j}',t==j) for j in [1,2,3]]:
        result[group]={}
        for j,name in enumerate(names):
            m=mask & np.isfinite(b[:,j])
            assert np.array_equal(m,mask & np.isfinite(c[:,j]))
            x,y=b[m,j].mean(dtype=float),c[m,j].mean(dtype=float)
            if j<12:
                old=ref['metrics'][f'{group}/NDPNet/{name}']
                assert abs(x-old['mean'])<1e-5 and m.sum()==old['count'],(name,old,x,m.sum())
            result[group][name]=dict(count=int(m.sum()),native=x,a2=y,reduction=100*(1-y/x))
    print(result['micro'])
    (model/'heldout.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
