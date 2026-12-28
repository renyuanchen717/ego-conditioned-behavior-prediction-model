"""Compare A2 alone and A2 with auxiliary proposal knots, on identical plan batches."""
import json,time
from collections import Counter
import torch
import numpy as np
from novel import basis,expand,frozen,load,dest,out
from novel_eval import proposal,compact,protected
from novel_fast import fast
from multiplan import feature_matrix,root

@torch.inference_mode()
def run():
    rank,offset=frozen()
    net=proposal('plan')
    mat=basis()
    counts=Counter(load(out/'val/000.pt')['scene'])
    results=[]
    for lo,hi in [(8,12),(25,35),(55,75)]:
        s=next(k for k,v in counts.items() if lo<=v<=hi)
        raw=load(root/'features'/s[:2]/(s+'.pt'))
        idx=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten()
        a=len(idx)
        x={k:raw[k][idx].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        current=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        def predict(plans,kind):
            p=len(plans)
            def broad(k):
                return x[k].expand(p,*x[k].shape).flatten(0,1)
            n=broad('native')
            f=feature_matrix(n,broad('native_prob'),broad('origin'),broad('yaw'),broad('types'),
                        current.expand(p*a,-1),plans[:,None].expand(-1,a,-1,-1).flatten(0,1))
            z=broad('agent_features')
            prob=(f[:,:,0]+rank(f,z).squeeze(-1)).softmax(1)
            y=n+expand(offset(f,z).reshape(-1,6,8,2),mat)
            if kind=='base':return y,prob
            ctrl,score=net(net.inputs(f,z))
            if kind=='aux':return y,prob,ctrl,score
            if kind=='ten':return y,prob,expand(ctrl,mat),score
            if kind=="cuda":return fast(y,prob,ctrl,score,mat),prob
            if kind=="protected":return protected(y,prob,ctrl,score,mat)[0],prob
            return compact(y,prob,ctrl,score,mat)[0],prob
        y,p,k,q=predict(plans,'aux')
        for ref,val in zip((y,p),predict(plans,'base')):assert torch.equal(ref,val)
        order=torch.tensor([575,0,0,55],device='cuda')
        for ref,val in zip((y,p,k,q),predict(plans[order],'aux')):
            torch.testing.assert_close(ref.view(576,a,*ref.shape[1:])[order].flatten(0,1),val,atol=5e-5,rtol=1e-4)
        ar=torch.arange(len(y),device='cuda')
        assert torch.equal(y[ar,p.argmax(1)],predict(plans,'six')[0][ar,p.argmax(1)])
        assert torch.equal(predict(plans,"protected")[0],predict(plans,"cuda")[0])
        samples={name:[] for name in ('base','aux','ten','six','protected','cuda')}
        rng=np.random.default_rng(3407)
        for r in range(45):
            for name in rng.permutation(list(samples)):
                torch.cuda.synchronize()
                start=time.perf_counter()
                predict(plans,name)
                torch.cuda.synchronize()
                if r>=5:samples[name].append(1000*(time.perf_counter()-start))
        item=dict(scene=s,targets=a,ms={k:list(np.percentile(v,[50,95])) for k,v in samples.items()})
        print(item,flush=True)
        results.append(item)
    (dest/'bench.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
