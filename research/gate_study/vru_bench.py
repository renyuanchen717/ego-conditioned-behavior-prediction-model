"""Paired A4 and typed benchmarks, sensor inputs resident on GPU."""
from joint_fast import Predictor
from vru_graph import Replay
from vru_infer import Routed,dest
from audit import root,load,out
from collections import Counter
import json,time
import torch,numpy as np

@torch.inference_mode()
def run():
    models=[Predictor(3.,.08),Predictor(3.,.08)]
    models[1].net=Routed()
    counts=Counter(load(out/'val/000.pt')['scene'])
    scenes=[next(s for s,n in counts.items() if l<=n<=h) for l,h in [(8,12),(25,35),(55,75)]]
    scenes+=list(dict.fromkeys(json.loads(l)['scene'] for l in (root/'val.jsonl').open() if any(r[1]==3 for r in json.loads(l)['reactors'])))[:6]
    results=[]
    for s in scenes:
        raw=load(root/'features'/s[:2]/(s+'.pt'))
        if 'reason' in raw:continue
        idx=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten()
        types=raw['types'][idx]
        if s not in scenes[:3] and not (types==3).any():continue
        models[1].net.prepare(types)
        x={k:raw[k][idx].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        current=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        base=models[0](x,current,plans)
        pred=models[1](x,current,plans)
        take=torch.tensor([575,0,0,37],device='cuda')
        small=models[1](x,current,plans[take])
        for b,y,q in zip(base,pred,small):
            assert torch.equal(b[:,types==1],y[:,types==1])
            torch.testing.assert_close(y[take],q,atol=5e-5,rtol=1e-4)
        rng=np.random.default_rng(3407)
        torch.cuda.synchronize()
        start=time.perf_counter()
        graph=Replay(x,current,plans,types)
        torch.cuda.synchronize()
        build=1000*(time.perf_counter()-start)
        other=plans.flip(0)
        for value,expected in zip(graph(x,current,other,types),models[1](x,current,other)):
            assert torch.equal(value,expected)
        for value,expected in zip(graph(x,current,plans,types),pred):
            assert torch.equal(value,expected)
        samples=[[],[],[]]
        for r in range(45):
            for j in rng.permutation(3):
                torch.cuda.synchronize()
                start=time.perf_counter()
                if j==2:graph(x,current,plans,types)
                else:models[j](x,current,plans)
                torch.cuda.synchronize()
                if r>=5:samples[j].append(1000*(time.perf_counter()-start))
        item=dict(build=build,scene=s,targets=len(idx),ped=int((types==2).sum()),bike=int((types==3).sum()),
                  ms=np.percentile(samples,[50,95],axis=1).T.tolist())
        print(item,flush=True)
        results.append(item)
        if len(results)>=6:break
    (dest/'bench.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
