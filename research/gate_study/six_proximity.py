"""10 Hz factual proximity diagnostics. No tuning, not an oriented collision test."""
from functools import partial
import numpy as np
from heldout import root,batch,feature_matrix
from interaction_k12.frames import to_local
from six_eval import torch,json,folder,models,basis,decode

def rates(flags,truth,mask):
    pos=mask&truth
    neg=mask&~truth
    return dict(missed=int((pos&~flags).sum()),positive=int(pos.sum()),fp=int((neg&flags).sum()),negative=int(neg.sum()))

@torch.inference_mode()
def main():
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    assert len(set(ids))==len(ids)==31500
    nets=[models(False),models(True)]
    mat=basis()
    rows=[]
    for count,skip,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,cur,plan,s,u=d
        ego=to_local(plan,o[:,None],y[:,None]).cuda()
        f=feature_matrix(n,p,o,y,t,cur,plan).cuda()
        choices=[(n.cuda(),p.cuda())]+[decode(net,m,f,a.cuda(),n.cuda(),mat,True)[:2] for net,m in nets]
        parts=[(g.cuda()-ego).norm(dim=-1)]
        for z,prob in choices:
            dist=(z-ego[:,None]).norm(dim=-1)
            ar=torch.arange(len(n),device=n.device)
            parts.extend([dist[ar,prob.argmax(1)],dist.amin(1)])
        rows.append((s,u,v.all(1),torch.stack(parts,1).cpu()))
    scene,uid,full,dist=[torch.cat(q).numpy() for q in zip(*rows)]
    prev=np.load(folder/'test_pairs.npz')
    np.testing.assert_array_equal(prev['scene'],scene)
    np.testing.assert_array_equal(np.load(folder.parent/'joint_v1/test_errors.npz')['uid'],uid)
    result={}
    for radius in [3,4,5]:
        near=dist<=radius
        eligible=full&~near[:,0,:50].any(1)
        alert=near[:,:,50:].any(2)
        r={}
        for j,name in enumerate(['native_top','native_any','A4_top','A4_any','six_top','six_any'],1):
            r[name]=rates(alert[:,j],alert[:,0],eligible)
        pos=eligible&alert[:,0]
        # Every scene is a cluster, including repeated targets in one scene.
        _,inv=np.unique(scene[pos],return_inverse=True)
        n=inv.max()+1
        delta=alert[pos,3].astype(float)-alert[pos,5]
        values=np.column_stack([np.bincount(inv,weights=delta),np.bincount(inv)])
        rng=np.random.default_rng(3407)
        sums=values[rng.integers(n,size=(2000,n))].sum(1)
        r['miss_change_pp']=np.percentile(100*sums[:,0]/sums[:,1],[2.5,95,97.5]).tolist()
        result[radius]=r
        print(radius,r,flush=True)
    (folder/'proximity.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
