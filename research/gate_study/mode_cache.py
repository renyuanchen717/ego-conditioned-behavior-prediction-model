"""Rebuild matched native and A2 trajectories, without using test labels in prediction."""
from functools import partial
import hashlib,json
import numpy as np
import torch
from heldout import root,model,load,batch,ModeHead,interpolate,feature_matrix

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    meta=json.loads((model/'heldout.json').read_text())
    path=model/'offset.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['weights']['offset']
    head=ModeHead(16).eval()
    head.load_state_dict(load(path))
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    assert len(set(ids))==len(ids)==31500
    ref=np.load(model/'heldout_errors.npz')
    parts=[]
    scenes=0
    for count,skip,data in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        scenes+=count
        n,p,o,y,t,a,gt,v,cur,plan,s,u=data
        f=feature_matrix(n,p,o,y,t,cur,plan)
        pred=n+interpolate(head(f,a))
        assert torch.isfinite(pred).all()
        parts.append((s,u,t,n,pred,gt,v))
    d={k:torch.cat(x).numpy() for k,x in zip(['scene','uid','types','native','a2','gt','valid'],zip(*parts))}
    assert scenes==meta['scenes'] and len(set(zip(d['scene'],d['uid'])))==meta['reactors']==len(d['uid'])
    for k in ('scene','types'):np.testing.assert_array_equal(d[k],ref[k])
    for k,r in [('native','baseline'),('a2','a2')]:
        dist=np.linalg.norm(d[k]-d['gt'][:,None],axis=-1)
        for j,h in enumerate([30,50,80]):
            valid=d['valid'][:,:h]
            ade=((dist[:,:,:h]*valid[:,None]).sum(2)/valid.sum(1)[:,None]).min(1)
            np.testing.assert_allclose(ade,ref[r][:,4*j+2],atol=2e-5,rtol=2e-6)
            m=valid[:,-1]
            np.testing.assert_allclose(dist[m,:,h-1].min(1),ref[r][m,4*j+3],atol=2e-5,rtol=2e-6)
    np.savez(model/'modes_test.npz',**d)
    print(scenes,len(d['uid']),d['valid'].all(1).sum())
if __name__=='__main__':main()
