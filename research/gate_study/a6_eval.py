"""Frozen evaluation. Runs inference without access to lane caches or future labels."""
from functools import partial
from heldout import root,batch,feature_matrix
from a6_fit import out,decode,metrics,models,torch,json,np,basis
import sys
from joint_fast import Predictor

def predictor(new):
    pred=Predictor(3.,.08)
    pred.net,pred.motion=models(True)
    if new:
        state=torch.load(out/'candidate.pt',map_location='cpu',weights_only=True)
        assert state['name']==json.loads((out/'hold.json').read_text())['selected']
        pred.net.load_state_dict(state['joint'])
        pred.motion.load_state_dict(state['motion'])
        pred.mat=state['mat'].cuda()
    return pred

@torch.inference_mode()
def run(split):
    assert split in ['val','test']
    dest=out/split
    dest.mkdir(exist_ok=True)
    ids=[json.loads(l)['scene'] for l in (root/(split+'.jsonl')).open()]
    assert len(ids)==len(set(ids))
    nets=[predictor(False),predictor(True)]
    rows=[]
    for _,_,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,cur,plan,s,u=d
        f=feature_matrix(n,p,o,y,t,cur,plan).cuda()
        data=[s,u,t,o,y,v,g]
        for net in nets:
            args=net.net,net.motion,f,a.cuda(),n.cuda(),net.mat
            z,q,*_=decode(*args,True)
            assert torch.equal(z,decode(*args)[0])
            e=metrics(z,q,g.cuda(),v.cuda())
            order=q.argsort(dim=1,descending=True,stable=True)
            sorted_y=z.gather(1,order[:,:,None,None].expand(-1,-1,80,2))
            assert torch.equal(sorted_y[:,0],z[torch.arange(len(z)),q.argmax(1)])
            data.extend([sorted_y.cpu(),e.cpu()])
        rows.append(data)
    keys=['scene','uid','typ','origin','yaw','valid','gt','native','baseline','six','candidate']
    data={k:torch.cat(q).numpy() for k,q in zip(keys,zip(*rows))}
    assert len(data['uid'])=={'test':41060,'val':41609}[split]
    assert len(set(zip(data['scene'],data['uid'])))==len(data['uid'])
    if split=='test':
        audit=out.parent/'six_v1/feasible'
        for k in ['scene','uid','typ','valid']:np.testing.assert_array_equal(data[k],np.load(audit/(k+'.npy')))
        np.testing.assert_allclose(data['native'],np.load(audit/'six.npy'),atol=1e-5,rtol=1e-5)
    for k,v in data.items():np.save(dest/(k+'.npy'),v)
    print(split,len(data['uid']),np.nanmean(data['candidate'].astype(float),0),flush=True)

if __name__=='__main__':run(sys.argv[1])
