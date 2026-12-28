"""Historical full factual test. Never select epochs using this panel."""
from functools import partial
from heldout import root,batch,feature_matrix
from six_eval import torch,json,run

def main():
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    assert len(ids)==len(set(ids))==31500
    rows=[]
    for count,skip,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,cur,plan,s,u=d
        f=feature_matrix(n,p,o,y,t,cur,plan)
        rows.append((n,p,t,a,g,v,s,u,f))
    keys=['native','prob','typ','agent','gt','valid','scene','uid','features']
    data={k:torch.cat(v).cuda() for k,v in zip(keys,zip(*rows))}
    assert len(data['uid'])==41060
    data['reactor']=torch.ones_like(data['typ'],dtype=torch.bool)
    # Torch CUDA indexing does not support uint64. Keep the scene ID bit pattern.
    data['scene']=data['scene'].view(torch.int64)
    run(data,'test')

if __name__=='__main__':main()
