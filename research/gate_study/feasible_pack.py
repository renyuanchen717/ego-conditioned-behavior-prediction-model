"""Reproduce A5-Six outputs and verify against the historical test before the audit."""
from functools import partial
import numpy as np
from heldout import root,batch,feature_matrix
from six_eval import torch,json,models,basis,decode,folder
from six_fit import metrics
out=folder/'feasible'
@torch.inference_mode()
def main():
    out.mkdir(exist_ok=True)
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    assert len(set(ids))==len(ids)==31500
    mat=basis()
    net,m=models(True)
    rows=[]
    for count,skip,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,cur,plan,s,u=d
        f=feature_matrix(n,p,o,y,t,cur,plan).cuda()
        z,q,*_=decode(net,m,f,a.cuda(),n.cuda(),mat,True)
        e=metrics(z,q,g.cuda(),v.cuda())
        assert torch.isfinite(z).all()
        def ordered(mu,prob):
            idx=prob.argsort(1,descending=True)
            return mu.gather(1,idx[:,:,None,None].expand(-1,-1,80,2)).cpu()
        rows.append((s,u,t,o,y,v,g,ordered(n,p),ordered(z,q),e.cpu()))
    data={k:torch.cat(v).numpy() for k,v in zip(['scene','uid','typ','origin','yaw','valid','gt','native','six','err'],zip(*rows))}
    prior=np.load(folder/'test_pairs.npz')
    for k in ['scene','typ']:np.testing.assert_array_equal(data[k],prior[k])
    np.testing.assert_array_equal(data['uid'],np.load(folder.parent/'joint_v1/test_errors.npz')['uid'])
    np.testing.assert_allclose(data['err'],prior['a'][:,:17],atol=1e-5,rtol=1e-5)
    for k,x in data.items():np.save(out/(k+'.npy'),x)
    print(len(data['scene']),int((data['typ']==1).sum()))
if __name__=='__main__':main()
