"""Validation only. Paired scene bootstrap, including all reactors and close approaches."""
import numpy as np
from six_fit import folder,trained,evaluate,decode,basis,torch,json
from joint_eval import validation
from independent import load

keys=[m+str(h) for h in [3,5,8] for m in ['ADE','FDE','minADE','minFDE']]+['ADE3_5','ADE5_8','behavior','geo','joint','late_miss','late_fp']
def models(new):
    n,m=trained('joint'),trained('motion')
    if new:
        state=load(folder/'selected.pt')
        n.load_state_dict(state['joint'])
        m.load_state_dict(state['motion'])
    return n,m

def summarize(scene,b,a,reps=2000):
    assert np.array_equal(np.isnan(b),np.isnan(a))
    k=b.shape[1]
    scene,inv=np.unique(scene,return_inverse=True)
    x=np.zeros((len(scene),3*k))
    np.add.at(x,inv,np.column_stack([np.nan_to_num(b),np.nan_to_num(a),np.isfinite(a)]))
    def changes(t):
        ref,new,count=np.split(t,3,axis=-1)
        with np.errstate(invalid='ignore',divide='ignore'):
            rel=(new[:,:14]/ref[:,:14]-1)*100
            return np.column_stack([rel,(rel[:,0]+rel[:,4])/2,100*(new[:,14:]-ref[:,14:])/count[:,14:]])
    point=changes(x.sum(0,keepdims=True))[0]
    res=dict(n=len(a),scenes=len(scene),valid=np.isfinite(a).sum(0).tolist())
    for name,z in [('base',b),('new',a)]:
        res[name]=dict(zip(keys,np.nanmean(z,0).tolist()))
    rng=np.random.default_rng(3407)
    samples=[]
    for _ in range(reps//50):
        w=np.stack([np.bincount(rng.integers(len(scene),size=len(scene)),minlength=len(scene)) for _ in range(50)])
        samples.append(changes(w@x))
    q=np.nanpercentile(np.concatenate(samples),[2.5,95,97.5],axis=0)
    res['change']=dict(zip(keys[:14]+['primary']+keys[14:],np.column_stack([point,q.T]).tolist()))
    return res

@torch.inference_mode()
def run(d,name_out="val"):
    assert name_out in ("val","test")
    ids=d['reactor'].nonzero().flatten()
    f=d['features'][ids]
    ego=d['native'][ids,0,9::10]-30*f[:,0,22:38].reshape(-1,8,2)
    # Validate sign and scale using all native modes.
    torch.testing.assert_close(d['native'][ids,:,9::10]-30*f[:,:,22:38].reshape(-1,6,8,2),
                               ego[:,None].expand(-1,6,-1,-1),atol=5e-5,rtol=1e-5)
    close=(30*f[:,:,22:38].reshape(-1,6,8,2)).norm(dim=-1).amin((1,2))<=4
    near=(d['gt'][ids,9::10]-ego).norm(dim=-1)<=4
    eligible=d['valid'][ids].all(1)&~near[:,:5].any(1)
    late=near[:,5:].any(1)
    stats=[]
    for new in ([False,True,None] if name_out=="test" else [False,True]):
        if new is None:
            from six_fit import metrics
            y,p=d['native'][ids],d['prob'][ids]
            r=metrics(y,p,d['gt'][ids],d['valid'][ids])
        else:
            n,m=models(new)
            r=evaluate(d,ids,n,m)
            args=n,m,f,d['agent'][ids],d['native'][ids],basis()
            y,p,*_=decode(*args,True)
            check=decode(*args)[0]
            assert torch.equal(check,y)
        top=y[torch.arange(len(y),device=y.device),p.argmax(1)]
        pred=((top[:,59::10]-ego[:,5:]).norm(dim=-1)<=4).any(1)
        miss=(~pred).float().masked_fill(~(eligible&late),torch.nan)
        fp=pred.float().masked_fill(~(eligible&~late),torch.nan)
        stats.append(torch.column_stack([r,miss,fp]).double().cpu().numpy())
    scene=d['scene'][ids].cpu().numpy()
    if name_out=="test":scene=scene.view(np.uint64)
    typ=d['typ'][ids].cpu().numpy()
    close=close.cpu().numpy()
    np.savez(folder/(name_out+'_pairs.npz'),scene=scene,typ=typ,close=close,b=stats[0],a=stats[1])
    report={}
    for name,mask in [('all',typ>0),('close',close),('vehicle',typ==1),('ped',typ==2),('bike',typ==3)]:
        r=summarize(scene[mask],stats[0][mask],stats[1][mask])
        report[name]=r
        print(name,r['n'],r['change']['primary'],r['change']['joint'],flush=True)
    if name_out=="test":
        prior=np.load(folder.parent/'joint_v1/test_errors.npz')
        np.testing.assert_array_equal(prior['scene'],scene)
        np.testing.assert_array_equal(prior['uid'],d['uid'].cpu().numpy())
        np.testing.assert_allclose(prior['new'],stats[0][:,:14],atol=1e-5,rtol=1e-5)
        report['native']=summarize(scene,stats[2],stats[1])
        np.save(folder/'native.npy',stats[2])
    def safe(t):
        if isinstance(t,dict):return {k:safe(v) for k,v in t.items()}
        if isinstance(t,list):return [safe(v) for v in t]
        return None if isinstance(t,float) and not np.isfinite(t) else t
    (folder/(name_out+'.json')).write_text(json.dumps(safe(report),indent=2,allow_nan=False))
if __name__=='__main__':run(validation())
