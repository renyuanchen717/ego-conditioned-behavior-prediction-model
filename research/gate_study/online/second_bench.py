"""Top-1 vs Top-1 with extra second mode proximity flags. GPU-resident inputs."""
from second_mode import predictor,dest,root,torch,expand,to_local,np,json,windows
from joint_fast import shared
from audit import load
import time

@torch.inference_mode()
def main():
    net=predictor(True)
    fit=json.loads((dest/'second_mode.json').read_text())['fit_vehicle']
    cut=torch.tensor([fit[f'{l}_{h}']['threshold'] for l,h in windows],device='cuda')
    results=[]
    for sid in ['a607bb38ed93b888','79f60bd07f4c9ef4','4680e1fb10c57daa']:
        raw=load(root/'features'/sid[:2]/(sid+'.pt'))
        ix=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten()
        a=len(ix)
        x={k:raw[k][ix].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        cur=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        rows=torch.arange(576*a,device='cuda')
        agent=rows%a
        def decode(second):
            z,l=net.net(shared(x,cur,plans),x['agent_features'].expand(576,-1,-1).flatten(0,1))
            p=l.softmax(1)
            first=p.argmax(1)
            def path(i):return x['native'][agent,i]+expand(z[rows,i],net.mat)
            y=path(first)
            if not second:return y,None
            p.scatter_(1,first[:,None],-1.)
            other=p.argmax(1)
            ego=to_local(plans[:,None],x['origin'][None,:,None],x['yaw'][None,:,None]).reshape(-1,80,2)
            hit=(path(other)-ego).square().sum(-1)<=16
            near=torch.stack([hit[:,l:h].any(1) for l,h in windows],1)
            return y,near&(p[rows,other,None]>cut)
        ref,_=decode(False)
        top,alert=decode(True)
        assert torch.equal(top,ref) and alert.shape==(576*a,3)
        times=[[],[]]
        rng=np.random.default_rng(3407)
        for i in range(110):
            for j in rng.permutation(2):
                torch.cuda.synchronize()
                start=time.perf_counter()
                decode(j)
                torch.cuda.synchronize()
                if i>=10:times[j].append(1000*(time.perf_counter()-start))
        results.append(dict(targets=a,top_ms=np.percentile(times[0],[50,95]).tolist(),extra_ms=np.percentile(times[1],[50,95]).tolist()))
        print(results[-1],flush=True)
    (dest/'second_bench.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
