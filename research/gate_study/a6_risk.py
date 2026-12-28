"""10 Hz factual 4m proximity with identical GT eligibility, no threshold tuning."""
from a6_eval import predictor,feature_matrix,out,root,torch,np,json,batch,partial
from interaction_k12.frames import to_local
from a6_report import flags

@torch.inference_mode()
def main():
    dest=out/'test'
    ids=[json.loads(l)['scene'] for l in (root/'test.jsonl').open()]
    rows=[]
    nets=[predictor(False),predictor(True)]
    for _,_,d in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=12,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,_,_,cur,plan,s,u=d
        f=feature_matrix(n,p,o,y,t,cur,plan).cuda()
        slots=torch.stack([net.net(f,a.cuda())[1].softmax(1).argmax(1) for net in nets],1).cpu()
        rows.append((s,u,to_local(plan,o[:,None],y[:,None]),slots))
    scene,uid,ego,modes=[torch.cat(q).numpy() for q in zip(*rows)]
    load=lambda k:np.load(dest/(k+'.npy'),mmap_mode='r')
    for k,v in [('scene',scene),('uid',uid)]:np.testing.assert_array_equal(load(k),v)
    def near(paths):
        return np.concatenate([np.linalg.norm(paths[b]-ego[b,None],axis=-1)
                               for b in np.array_split(np.arange(len(scene)),80)])
    truth_dist=near(load('gt')[:,None])[:,0]
    gt=truth_dist<=4
    full=load('valid').all(1)
    distance=np.stack([near(load(k)) for k in ['native','six']],axis=1)
    pred=distance<=4
    r={}
    # Window and slot diagnostics only. No retuning of weights or thresholds.
    m=full&~gt[:,:30].any(1)&gt[:,30:50].any(1)
    dmin=distance[:,:,:,30:50].min(-1)
    prev,new=dmin[:,0,0]<=4,dmin[:,1,0]<=4
    np.save(dest/'test_order.npy',modes)
    added=m&prev&~new
    r['mid_details']=dict(lost=int(added.sum()),regained=int((m&~prev&new).sum()),
        within25cm=int((added&(dmin[:,1,0]<=4.25)).sum()),
        other_hit=int((added&(dmin[:,1].min(1)<=4)).sum()),
        changed_slot=int((added&(modes[:,0]!=modes[:,1])).sum()),
        vehicles=int((added&(load('typ')==1)).sum()))
    np.save(dest/'min_dist.npy',dmin)
    print(r['mid_details'],flush=True)
    for key,l,h in [('mid',30,50),('late',50,80)]:
        valid=full&~gt[:,:l].any(1)
        truth=gt[:,l:h].any(1)
        hit=pred[:,:,:,l:h].any(-1)
        for name,alarm in [('top',hit[:,:,0]),('any',hit.any(2))]:
            r[key+name]=dict(miss=flags(scene,~alarm,valid&truth),false=flags(scene,alarm,valid&~truth))
    assert r['latetop']['miss']['A5']==354
    print(r)
    (out/'risk.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
