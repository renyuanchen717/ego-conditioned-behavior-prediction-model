"""Three fixed WOMD scenes, 576 plans. Separate CPU lane search and GPU costs."""
import json,time,torch,numpy as np
from lane_cache import Scenario,paths,root,bounds
from lane_model import dest,load,basis,trained,expand,context,knots
from lane_shared import Static,prepare
from lane_model import LaneNet,candidates,shape
from joint_fast import shared,select
from vru_infer import Routed

def scene_map(s,ids):
    d=next(d for d in map(json.loads,(root/'val.jsonl').open()) if d['scene']==s)
    i=root/'records/val'/(d['shard'].split('/')[-1]+'.index')
    sid,offset,length,anchor=next(l.split() for l in i.read_text().splitlines() if l.startswith(s+' '))
    with i.with_suffix('.tfrecord').open('rb') as f:
        f.seek(int(offset))
        scene=Scenario.FromString(f.read(int(length)))
    assert scene.scenario_id==sid
    lanes={m.id:(np.array([(p.x,p.y) for p in m.lane.polyline]),list(m.lane.exit_lanes))
                   for m in scene.map_features if m.HasField('lane') and m.lane.type in (1,2)}
    states={t.id:t.states[int(anchor)] for t in scene.tracks}
    def search(index=None):
        return tuple(np.array(z) for z in zip(*(paths(states[i],lanes,index) if i is not None else (np.zeros((6,81,2)),np.zeros(6),0.) for i in ids)))
    timings=[]
    for _ in range(5):
        start=time.perf_counter()
        result=search()
        timings.append((time.perf_counter()-start)*1000)
    indexed=[]
    for _ in range(5):
        start=time.perf_counter()
        fast=search(bounds(lanes))
        indexed.append((time.perf_counter()-start)*1000)
        for a,b in zip(result,fast):np.testing.assert_array_equal(a,b)
    return [torch.as_tensor(a,dtype=torch.float32,device='cuda') for a in result],float(np.median(timings)),float(np.median(indexed))

def vectorized(n,lanes,length):
    y=n[:,:,9::10]
    arc=torch.diff(y,dim=2,prepend=torch.zeros_like(y[:,:,:1])).norm(dim=-1).cumsum(-1)
    d=arc[:,:,None,:].expand(-1,-1,6,-1)
    loc=lanes[:,None].expand(-1,6,-1,-1,-1)
    z=knots(loc.flatten(0,1),d.flatten(0,1)).reshape(len(n),6,6,8,2)
    err=(z-y[:,:,None]).norm(dim=-1).mean(-1)
    err=err.masked_fill((length[:,None]<d[:,:,:,-1])|(length[:,None]==0),torch.inf)
    cost,ix=err.min(-1)
    chosen=z.gather(2,ix[:,:,None,None,None].expand(-1,-1,1,8,2)).squeeze(2)
    return torch.where((cost<4)[:,:,None,None],chosen-y,0)

@torch.inference_mode()
def main(progress=False):
    if progress:
        from progress_fast import Auxiliary,SharedAuxiliary,out
        blind=SharedAuxiliary()
        extra_head=Auxiliary()
    net=Static().cuda()
    net.load_state_dict(load(dest/'static.pt'))
    aux=LaneNet().cuda().eval()
    aux.load_state_dict(load(dest/'lane.pt'))
    base=Routed()
    mat=basis()
    motion=trained('motion')
    results=[]
    for sid in ['a607bb38ed93b888','79f60bd07f4c9ef4','4680e1fb10c57daa']:
        raw=load(root/'features'/sid[:2]/(sid+'.pt'))
        idx=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten()
        a=len(idx)
        typ=raw['types'][idx]
        base.prepare(typ)
        x={k:raw[k][idx].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        ids=[int(raw['agent_ids'][i]) if t==1 else None for i,t in zip(idx.tolist(),typ.tolist())]
        (lanes,length,speed),cpu,indexed=scene_map(sid,ids)
        if progress:extra_head.prepare(x,lanes,length,speed)
        current=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        if progress:
            def blind_setup():
                blind.prepare(x,lanes,length,speed,shared(x,current,plans[:1]))
            blind_setup()
        n=x['native']
        p=x['native_prob']
        assert torch.equal(vectorized(n,lanes,length),context(n,lanes,length))
        def cache():
            return expand(net(n,vectorized(n,lanes,length),speed,p),mat)
        delta=cache()
        assert torch.equal(delta,prepare(net,n,p,lanes,length,speed,mat)[0])
        assert (delta[typ!=1]==0).all()
        def predict(plans,mode):
            f=shared(x,current,plans)
            agent=x['agent_features'].expand(len(plans),-1,-1).flatten(0,1)
            z,l=base(f,agent)
            y=n[None]+expand(z,mat).view(len(plans),a,6,80,2)
            if mode=='cached':y=y+delta
            elif mode=='fresh':y=y+cache()
            ctrl,s=motion(f,agent)
            prob=l.softmax(1)
            pred=select(y.flatten(0,1),prob,ctrl,s.masked_fill(s.softmax(1)<.08,-torch.inf),mat,3.)
            if mode=='blind':return (pred,*blind(pred))
            if mode in ('progress','eager'):
                return (pred,*extra_head(pred,f,mode=='progress'))
            if mode!='aux':return pred
            def repeat(t):return t[None].expand(len(plans),*t.shape).flatten(0,1)
            path,ok,feat=candidates(pred,prob,repeat(lanes),repeat(length),repeat(speed))
            proposal,logit=aux.generate(f,path,feat)
            extra=expand(proposal,mat)
            novel=(shape(extra)[:,:,None]!=shape(pred)[:,None,:]).all(2)
            value,ix=logit.masked_fill(~(novel&ok),-torch.inf).max(1)
            return pred,extra[torch.arange(len(ix),device=ix.device),ix],value.isfinite()
        fast=predict(plans,'cached')
        assert torch.equal(fast,predict(plans,'fresh'))
        take=torch.tensor([575,0,0,37],device='cuda')
        torch.testing.assert_close(fast.view(576,a,6,80,2)[take].flatten(0,1),predict(plans[take],'cached'),atol=5e-5,rtol=1e-4)
        ref,extra,ok=predict(plans,'aux')
        assert torch.equal(ref,predict(plans,'base'))
        assert not ok.view(576,a)[:,typ!=1].any()
        sample={k:[] for k in ('base','cached','fresh','prepare','aux')}
        if progress:
            ref,z,ix=predict(plans,'eager')
            same,q,j=predict(plans,'progress')
            assert torch.equal(ref,same) and torch.equal(same,predict(plans,'base'))
            assert torch.equal(ix,j),int((ix!=j).sum())
            torch.testing.assert_close(z,q,rtol=1e-5,atol=2e-5)
            assert (j.view(576,a)[:,typ!=1]==-1).all()
            _,qb,jb=predict(plans,'blind')
            _,qt,jt=predict(plans[take],'blind')
            assert torch.equal(jb.view(576,a)[take].flatten(),jt)
            torch.testing.assert_close(qb.view(576,a,80,2)[take].flatten(0,1),qt)
            assert (jb.view(576,a)[:,typ!=1]==-1).all()
            sample={k:[] for k in ['base','progress','eager','setup','blind','blind_setup']}
        rng=np.random.default_rng(3407)
        for r in range(45):
            for mode in rng.permutation(list(sample)):
                torch.cuda.synchronize()
                start=time.perf_counter()
                if mode=='blind_setup':blind_setup()
                elif mode=='setup':extra_head.prepare(x,lanes,length,speed)
                elif mode=='prepare':cache()
                else:predict(plans,mode)
                torch.cuda.synchronize()
                if r>=5:sample[mode].append((time.perf_counter()-start)*1000)
        results.append(dict(scene=sid,targets=a,cpu_search=cpu,cpu_indexed=indexed,ms={k:list(np.percentile(v,[50,95])) for k,v in sample.items()}))
        print(results[-1],flush=True)
    (out/'timing_shared.json' if progress else dest/'timing_indexed.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    import sys
    main('--progress' in sys.argv)
