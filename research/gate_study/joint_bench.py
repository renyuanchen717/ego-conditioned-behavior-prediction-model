"""Compare A2 and joint six-mode decoders, on identical plan batches."""
import json,time
from collections import Counter
import torch
import numpy as np
from novel import basis,expand,frozen,load,dest,out
from novel_eval import proposal,compact,protected
from joint_fast import Predictor,shared
from joint import dest as target
from multiplan import feature_matrix,root

@torch.inference_mode()
def run():
    rank,offset=frozen()
    new=Predictor(3.,.08)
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
            if kind=='fast':
                y,l=new(x,current,plans)
                return y.flatten(0,1),l.flatten(0,1)
            if kind=='a2_fast':
                f=shared(x,current,plans)
                z=broad('agent_features')
                prob=(f[:,:,0]+rank(f,z).squeeze(-1)).softmax(1)
                y=x['native'][None]+expand(offset(f,z).reshape(-1,6,8,2),mat).view(p,a,6,80,2)
                return y.flatten(0,1),prob
            n=broad('native')
            f=feature_matrix(n,broad('native_prob'),broad('origin'),broad('yaw'),broad('types'),
                        current.expand(p*a,-1),plans[:,None].expand(-1,a,-1,-1).flatten(0,1))
            z=broad('agent_features')
            if kind=='base':
                prob=(f[:,:,0]+rank(f,z).squeeze(-1)).softmax(1)
                y=n+expand(offset(f,z).reshape(-1,6,8,2),mat)
                return y,prob
            if kind=='features':return f
            delta,l=new.net(f,z)
            y=n+expand(delta,mat)
            prob=l.softmax(1)
            ctrl,score=new.motion(f,z)
            return protected(y,prob,ctrl,score.masked_fill(score.softmax(1)<.08,-torch.inf),mat,3.)[0],prob
        ref=predict(plans,'features')
        f=shared(x,current,plans)
        print('features',float((f-ref).abs().max()),flush=True)
        torch.testing.assert_close(f,ref,atol=1e-5,rtol=1e-5)
        y,p=predict(plans,'fast')
        yy,pp=predict(plans,'slow')
        print('prediction',float((y-yy).abs().max()),flush=True)
        torch.testing.assert_close(y,yy,atol=5e-5,rtol=1e-5)
        torch.testing.assert_close(p,pp,atol=1e-5,rtol=1e-5)
        order=torch.tensor([575,0,0,55],device='cuda')
        for ref,val in zip((y,p),predict(plans[order],'fast')):
            torch.testing.assert_close(ref.view(576,a,*ref.shape[1:])[order].flatten(0,1),val,atol=5e-5,rtol=1e-4)
        for v,w in zip(predict(plans,'base'),predict(plans,'a2_fast')):
            torch.testing.assert_close(v,w,atol=5e-5,rtol=1e-5)
        samples={name:[] for name in ('base','a2_fast','slow','fast')}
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
    (target/'bench.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
