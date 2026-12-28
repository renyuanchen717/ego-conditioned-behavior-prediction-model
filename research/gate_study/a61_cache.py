"""Recover the exact 10 Hz ego future on the pre-existing training subset."""
import json, torch, numpy as np
from heldout import root,batch
from interaction_k12.frames import to_local
from functools import partial
from itertools import islice
dest=root/'gate_study/a61_v1'
def main():
    dest.mkdir(exist_ok=True)
    meta=np.load(dest.parent/'a6_v1/ids.npz')
    ix={(int(s),int(u)):i for i,(s,u) in enumerate(zip(meta['scene'],meta['uid']))}
    ego=torch.full((len(ix),80,2),float('nan'))
    ids=[json.loads(l)['scene'] for l in islice((root/'train.jsonl').open(),48*1024)]
    for j,(_,_,d) in enumerate(torch.utils.data.DataLoader(ids,batch_size=256,num_workers=10,collate_fn=partial(batch,include_ids=True))):
        n,p,o,y,t,a,g,v,c,plan,s,u=d
        e=to_local(plan,o[:,None],y[:,None])
        for k,(scene,uid) in enumerate(zip(s.tolist(),u.tolist())):
            i=ix.get((scene%(2**63-1),uid))
            if i is not None:ego[i]=e[k]
        if j%32==0:print(j,flush=True)
    assert len(ego)==len(meta['scene']) and torch.isfinite(ego).all()
    np.save(dest/'ego.npy',ego.numpy())
    print('matched',len(ego))
if __name__=='__main__':main()
