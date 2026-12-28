"""Cache only event features, frozen predictor scores and factual labels."""
from functools import partial
import hashlib
import numpy as np
from heldout import root,batch,feature_matrix
from interaction_k12.frames import to_local
from six_eval import torch,json,folder,models,basis,decode
from joint import dest

out=folder/'risk_v1'

def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (folder/'selected.pt',dest/'joint.pt',dest/'motion.pt')}

@torch.inference_mode()
def main():
    out.mkdir(exist_ok=True)
    nets=[models(False),models(True)]
    mat=basis()
    seen=set()
    for split in ['train','val','test']:
        ids=[json.loads(l)['scene'] for l in (root/(split+'.jsonl')).open()]
        assert len(ids)==len(set(ids)) and seen.isdisjoint(ids)
        seen.update(ids)
        if split=='train':ids=[s for s in ids if int(s,16)%(2**63-1)%10==0]
        rows=[]
        for count,skip,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
            n,p,o,y,t,a,g,v,cur,plan,s,u=d
            ego=to_local(plan,o[:,None],y[:,None]).cuda()
            f=feature_matrix(n,p,o,y,t,cur,plan).cuda()
            gt=(g.cuda()-ego).norm(dim=-1)
            cols=[s,u,t,v.all(1),gt.cpu()]
            for net,m in nets:
                z,prob,*_=decode(net,m,f,a.cuda(),n.cuda(),mat,True)
                sep=(z-ego[:,None]).norm(dim=-1)
                cols.extend([sep.cpu(),prob.cpu()])
            rows.append(cols)
        data={k:torch.cat(q).numpy() for k,q in zip(['scene','uid','type','full','gt','A4','A4_p','A5','A5_p'],zip(*rows))}
        if split=='test':
            assert len(data['uid'])==41060
            np.testing.assert_array_equal(data['scene'],np.load(folder/'test_pairs.npz')['scene'])
        if split=='val':assert len(data['uid'])==41609
        for name in ['gt','A4','A5','A4_p','A5_p']:assert np.isfinite(data[name][data['full']]).all()
        np.savez(out/(split+'.npz'),**data)
        print(split,len(ids),len(data['uid']),data['full'].sum(),flush=True)
    (out/'hashes.json').write_text(json.dumps(hashes(),indent=2))
if __name__=='__main__':main()
