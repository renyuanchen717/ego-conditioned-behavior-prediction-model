"""GPU-only inference timing. Includes local ego projection and aggregation."""
import time
from risk_calibrate import json,out,torch,np
from risk_score import RiskScore
from six_eval import models
from joint_fast import Predictor
from interaction_k12.frames import to_local
from audit import root,load

@torch.inference_mode()
def main():
    model=Predictor(3.,.08)
    model.net,model.motion=models(True)
    score=RiskScore(json.loads((out/'frozen.json').read_text()),'A5')
    rows=[]
    for sid in ['a607bb38ed93b888','79f60bd07f4c9ef4','4680e1fb10c57daa']:
        raw=load(root/'features'/sid[:2]/(sid+'.pt'))
        idx=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten()
        x={k:raw[k][idx].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        cur=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,576,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        def run(plans,with_score):
            y,p=model(x,cur,plans)
            if not with_score:return y,p
            ego=to_local(plans[:,None],x['origin'][None,:,None],x['yaw'][None,:,None])
            return score(y,p,ego).amax(1)
        ix=torch.tensor([575,0,0,37],device='cuda')
        pred=run(plans,True)
        assert pred.shape==(576,2) and torch.isfinite(pred).all()
        torch.testing.assert_close(pred[ix],run(plans[ix],True),atol=2e-5,rtol=1e-4)
        times=[[],[]]
        rng=np.random.default_rng(3407)
        for r in range(60):
            for i in rng.permutation(2):
                torch.cuda.synchronize()
                start=time.perf_counter()
                run(plans,i)
                torch.cuda.synchronize()
                if r>=10:times[i].append(1000*(time.perf_counter()-start))
        row={'scene':sid,'targets':len(idx),'six':np.percentile(times[0],[50,95]).tolist(),
             'risk':np.percentile(times[1],[50,95]).tolist()}
        rows.append(row)
        print(row,flush=True)
    (out/'timing.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
