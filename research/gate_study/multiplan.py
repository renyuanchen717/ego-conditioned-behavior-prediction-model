"""Offline G5 multi-plan scoring and candidate independence check on fixed inputs."""
import json
import sys
import torch
from study import Gate
from audit import root, out, load
sys.path.append(str(root/'candidate_study'))
from rank_features import feature_matrix

@torch.inference_mode()
def score(net,x,plans,idx):
    p,a=len(plans),len(idx)
    def broadcast(k):
        return x[k][idx].unsqueeze(0).expand(p,-1,*x[k].shape[1:]).flatten(0,1)
    f=feature_matrix(broadcast('native'),broadcast('native_prob'),broadcast('origin'),
                     broadcast('yaw'),broadcast('types'),x['ego_current'].expand(p*a,-1),
                     plans[:,None].expand(-1,a,-1,-1).flatten(0,1))
    logits=net(f,broadcast('agent_features'),plans.new_zeros(p*a,3))
    return (logits@plans.new_tensor([.30,.35,.35])).view(p,a)

def bench():
    path=out/'pilot_31'
    s=load(out/'val/000.pt')['scene'][0]
    fold=(int(s,16)%(2**63-1))%5
    x={k:v.cuda() for k,v in load(root/'features'/s[:2]/(s+'.pt')).items() if torch.is_tensor(v)}
    idx=(x['native_valid']&(x['types']>=1)&(x['types']<=3)).nonzero().flatten()
    net=Gate().cuda().eval()
    net.load_state_dict(load(path/f'G5_{fold}.pt')['model'])
    cut=json.loads((path/'results.json').read_text())['thresholds'][f'G5_{fold}']
    d=load(path/'paired.pt')
    ix=(d['scene']==int(s,16)%(2**63-1)).nonzero().flatten()
    ids=load(root/'features'/s[:2]/(s+'.pt'))['agent_ids']
    cols=[idx.tolist().index(ids.index(int(d['uid'][i]))) for i in ix]
    assert len(cols)>0
    plan=x['ego_plan']
    plans=plan[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
    ref=score(net,x,plans,idx)
    torch.testing.assert_close(ref[0,cols],d['scores']['G5'][ix].cuda(),rtol=1e-4,atol=1e-5)
    perm=torch.arange(575,-1,-1,device='cuda')
    check=score(net,x,plans[perm],idx)[perm]
    torch.testing.assert_close(ref,check)
    timings={}
    for p in (1,16,64,128,576):
        small=score(net,x,plans[:p],idx)
        torch.testing.assert_close(small,ref[:p],rtol=1e-4,atol=1e-5)
        assert torch.equal(small>=cut,ref[:p]>=cut)
        for _ in range(10):score(net,x,plans[:p],idx)
        events=[torch.cuda.Event(enable_timing=True) for _ in range(101)]
        events[0].record()
        for event in events[1:]:
            score(net,x,plans[:p],idx)
            event.record()
        torch.cuda.synchronize()
        t=torch.tensor([a.elapsed_time(b) for a,b in zip(events,events[1:])])
        timings[p]=dict(median_ms=float(t.median()),p95_ms=float(t.quantile(.95)))
    result=dict(scene=s,agents=len(idx),checked=len(cols),timings=timings)
    print(result)
    (path/'gate_timing.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':bench()
