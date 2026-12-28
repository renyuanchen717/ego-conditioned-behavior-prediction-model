"""Check the staged planner adapter on cached features with duplicates and a tail."""
import sys,os,json,torch
from pathlib import Path
here=Path(__file__).resolve().parent
run=here.parents[3]/'A576work/joint_compact_a6_full1'
root=Path(os.environ['RAD_OUTPUT'])
sys.path[:0]=[str(run/'code'),str(here.parent),str(root/'candidate_study')]
import optimized_forecast as adapter
from a6_eval import predictor
from audit import load
from unittest.mock import patch

@torch.inference_mode()
def main():
    model=predictor(True)
    for sid in ['a607bb38ed93b888','79f60bd07f4c9ef4','4680e1fb10c57daa']:
        raw=load(root/'features'/sid[:2]/(sid+'.pt'))
        idx=(raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)).nonzero().flatten().tolist()
        x={k:raw[k][idx].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        loc=run/'verify'/sid
        loc.mkdir(exist_ok=True,parents=True)
        os.environ.update(VE_OUTPUT=str(loc),AUDIT='0',RESEARCH_CONFIG=str(run/'code/joint.json'))
        net=adapter.BatchedForecast(16)
        xy=raw['ego_plan'][None]+torch.linspace(0,2,577)[:,None,None]*torch.linspace(0,1,80)[None,:,None]
        inv=torch.cat([torch.arange(577),torch.tensor([576,0,1])])
        net.memo=(torch.arange(577),inv)
        buff=[]
        net.net.register_forward_hook(lambda m,a,o:buff.append((a[0],o[1])))
        with patch.object(adapter,'build_inputs',return_value=(raw,list(range(len(raw['types']))))):
            top,pick=net.predict(None,torch.nn.functional.pad(xy[inv],(0,1)),None,idx)
        y,p=model(x,raw['ego_current'].cuda(),xy.cuda())
        mode=p.argmax(-1)
        ref=y[torch.arange(577)[:,None],torch.arange(len(idx)),mode]
        mismatch=torch.from_numpy(pick)!=mode.cpu()
        print("full",mismatch.sum().item(),mismatch.nonzero()[:5],flush=True)
        torch.testing.assert_close(torch.from_numpy(top)[~mismatch],ref.cpu()[~mismatch],rtol=1e-4,atol=5e-5)
        six_max=float((torch.from_numpy(top)-ref.cpu()).norm(dim=-1).max())
        chunks=[model(x,raw['ego_current'].cuda(),t) for t in xy.cuda().split(net.chunk)]
        vals,probs=[torch.cat(z) for z in zip(*chunks)]
        assert torch.equal(torch.from_numpy(pick),probs.argmax(-1).cpu())
        exact=vals[torch.arange(577)[:,None],torch.arange(len(idx)),probs.argmax(-1)]
        torch.testing.assert_close(torch.from_numpy(top),exact.cpu(),rtol=1e-4,atol=5e-5)
        def expanded(k):return x[k].expand(len(inv),*x[k].shape).flatten(0,1)
        features=adapter.feature_matrix(*(expanded(k) for k in ('native','native_prob','origin','yaw','types')),
            raw['ego_current'].cuda().expand(len(inv)*len(idx),-1),
            xy[inv].cuda()[:,None].expand(-1,len(idx),-1,-1).flatten(0,1))
        def packed(j):return torch.cat([k[j] for k in buff]).reshape(577,len(idx),6,-1)[inv].flatten(0,1)
        fast=packed(0)
        logits=packed(1).squeeze(-1)
        ctrl,l=model.net(features,expanded('agent_features'))
        j=l.softmax(1).argmax(1)
        ref=expanded('native')+(ctrl.transpose(-1,-2).contiguous()@model.mat).transpose(-1,-2)
        delta=(ref[torch.arange(len(j)),j]-torch.from_numpy(top).cuda()[inv].flatten(0,1)).norm(dim=-1)
        diff=j!=torch.from_numpy(pick).cuda()[inv].flatten()
        margin=l.topk(2,dim=1).values.diff(dim=1).abs().flatten()
        row=dict(same_chunk_max=float((torch.from_numpy(top)-exact.cpu()).norm(dim=-1).max()),
            flipped_margin=float(margin[diff].max()) if diff.any() else 0.,targets=len(idx),rows=len(j),flips=int(diff.sum()),lag_diff=int((fast[:,:,46:]!=features[:,:,46:]).any(2).any(1).sum()),
            max_logit=float((l-logits).abs().max()),max_xy=float(delta.max()),max_same=float(delta[~diff].max()),
            six_flips=int(mismatch.sum()),six_max=six_max)
        (loc/'parity.json').write_text(json.dumps(row))
        print(sid,row,flush=True)
if __name__=='__main__':main()
