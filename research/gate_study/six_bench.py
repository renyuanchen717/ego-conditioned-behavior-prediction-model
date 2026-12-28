"""Randomized paired full six-mode and compact Top-1 timings on resident tensors."""
import time,numpy as np
from six_eval import models,folder,torch,json
from joint_fast import Predictor,shared
from audit import root,load

@torch.inference_mode()
def main(a6=False):
    refs=[]
    for new in (False,True):
        if a6:
            from a6_eval import predictor,out
            model=predictor(new)
        else:
            model=Predictor(3.,.08)
            model.net,model.motion=models(new)
        refs.append(model)
    rows=[]
    for sid in ['a607bb38ed93b888','79f60bd07f4c9ef4','4680e1fb10c57daa']:
        raw=load(root/'features'/sid[:2]/(sid+'.pt'))
        idx=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten()
        a=len(idx)
        x={k:raw[k][idx].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        cur=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        def top(m,plans):
            f=shared(x,cur,plans)
            z,l=m.net(f,x['agent_features'].expand(len(plans),-1,-1).flatten(0,1))
            j=l.softmax(1).argmax(1)
            ar=torch.arange(len(j),device=j.device)
            return x['native'][ar%a,j]+(z[ar,j].transpose(1,2).contiguous()@m.mat).transpose(1,2)
        for m in refs:
            y,p=m(x,cur,plans)
            b=y.flatten(0,1)[torch.arange(576*a,device='cuda'),p.flatten(0,1).argmax(1)]
            torch.testing.assert_close(top(m,plans),b,rtol=1e-4,atol=5e-5)
            take=torch.tensor([575,0,0,37],device='cuda')
            torch.testing.assert_close(m(x,cur,plans[take])[0],y[take],rtol=1e-4,atol=5e-5)
        rng=np.random.default_rng(3407)
        times=[[] for _ in range(4)]
        for r in range(110):
            for j in rng.permutation(4):
                torch.cuda.synchronize()
                start=time.perf_counter()
                m=refs[j%2]
                if j<2:m(x,cur,plans)
                else:top(m,plans)
                torch.cuda.synchronize()
                if r>=10:times[j].append(1000*(time.perf_counter()-start))
        row={'scene':sid,'targets':a}
        names=['A5','A6','A5_top','A6_top'] if a6 else ['A4','six','A4_top','six_top']
        for name,t in zip(names,times):
            row[name]=np.percentile(t,[50,95]).tolist()
        rows.append(row)
        print(row,flush=True)
    ((out if a6 else folder)/'bench.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    import sys
    main('--a6' in sys.argv)
