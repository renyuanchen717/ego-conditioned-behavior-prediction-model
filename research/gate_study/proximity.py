"""Factual late proximity diagnostic on the frozen validation reactor cache."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import torch
from interaction_k12.frames import to_local
from audit import load,root,out
from online.head import ModeHead,interpolate

def targets(path):
    rows=load(path)
    byscene=defaultdict(list)
    for i,s in enumerate(rows['scene']):
        byscene[s].append(i)
    plan=torch.zeros_like(rows['gt'])
    agent=torch.zeros(len(plan),128)
    for s,idx in byscene.items():
        v=load(root/'features'/s[:2]/(s+'.pt'))
        ids=[int(u) for u in v['agent_ids']]
        j=[ids.index(int(rows['id'][k])) for k in idx]
        plan[idx]=to_local(v['ego_plan'][None],v['origin'][j,None],v['yaw'][j,None])
        agent[idx]=v['agent_features'][j]
    features=rows['features']
    torch.testing.assert_close(features[:,:,1:17].view(-1,6,8,2)-features[:,:,22:38].view(-1,6,8,2),
                               plan[:,None,9::10].expand(-1,6,-1,-1)/30,rtol=1e-5,atol=1e-5)
    return rows,agent,plan

def paths(x,p):
    return x[torch.arange(len(x)),p.argmax(-1)]

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    model=out/'residual_247'
    rank,offset=ModeHead(1).eval(),ModeHead(16).eval()
    rank.load_state_dict(load(model/'rank.pt'))
    offset.load_state_dict(load(model/'offset.pt'))
    parts=[]
    scenes=[]
    evidence=[]
    keys=('gt','native','M2I_ERD6','A2_all')
    with ProcessPoolExecutor(max_workers=6) as pool:
        for r,a,plan in pool.map(targets,sorted((root/'candidate_study/val_predictions').glob('*.pt'))):
            # Require continuous visibility throughout 8 s for both first-entry and late labels.
            keep=r['valid'].all(-1)
            f=r['features']
            native=paths(r['n'],r['pn'])
            base=torch.where(r['gate'][:,None,None],paths(r['30'],r['p30']),native)
            traj=r['n']+interpolate(offset(f,a))
            logits=f[:,:,0]+rank(f,a).squeeze(-1)
            pred=paths(traj,logits)
            gate=r['gate']
            base_modes=torch.where(gate[:,None,None,None],r['30'],r['n'])
            base_p=torch.where(gate[:,None],r['p30'],r['pn'])
            scores=[]
            for modes,weight in [(base_modes,base_p),(traj,logits.softmax(1))]:
                closest=(modes[:,:,50:]-plan[:,None,50:]).norm(dim=-1).amin(-1)
                scores.append((weight*(closest<=5)).sum(1))
            evidence.append(torch.stack(scores,1)[keep])
            d=(torch.stack([r['gt'],native,base,pred],1)-plan[:,None]).norm(dim=-1)
            parts.append(torch.stack([d[keep,:,:50].amin(2),d[keep,:,50:].amin(2)],2))
            scenes.extend(s for s,k in zip(r['scene'],keep.tolist()) if k)
    distance=torch.cat(parts)
    assert torch.isfinite(distance).all()
    _,sid=torch.tensor([int(s,16)%(2**63-1) for s in scenes]).unique(return_inverse=True)
    result={'fully_visible':len(distance),'scenes':len(set(scenes))}
    torch.manual_seed(3407)
    for radius in (3,5):
        early=distance[:,0,0]<=radius
        truth=distance[:,0,1]<=radius
        for subset,mask in [('late',torch.ones_like(truth)),('first_late',~early)]:
            pos=truth & mask
            neg=~truth & mask
            y=dict(positive=int(pos.sum()),negative=int(neg.sum()))
            for i,key in enumerate(keys[1:],1):
                hit=distance[:,i,1]<=radius
                y[key]=dict(misses=int((pos&~hit).sum()),false_positives=int((neg&hit).sum()),
                            miss_rate=float((~hit[pos]).float().mean()),fpr=float(hit[neg].float().mean()))
            diff=(distance[pos,3,1]>radius).float()-(distance[pos,2,1]>radius).float()
            ids=sid[pos].unique(return_inverse=True)[1]
            totals=torch.zeros(int(ids.max())+1,2).index_add_(0,ids,torch.stack([diff,torch.ones_like(diff)],1))
            boot=[]
            for _ in range(20):
                b=totals[torch.randint(len(totals),(100,len(totals)))].sum(1)
                boot.append(b[:,0]/b[:,1])
            y['miss_delta_quantiles_025_95_975']=torch.cat(boot).quantile(torch.tensor([.025,.95,.975])).tolist()
            result[f'{subset}_{radius}m']=y
    # Compare mode-mass rankings at the baseline's observed false positive count.
    # This diagnostic uses labels for evaluation only. It does not set a deployment threshold.
    mask=distance[:,0,0]>5
    pos=distance[mask,0,1]<=5
    budget=result['first_late_5m']['M2I_ERD6']['false_positives']
    mass=torch.cat(evidence)[mask]
    ranking={}
    for key,z in [('ERD6_top1',-distance[mask,2,1]),('A2_top1',-distance[mask,3,1]),
                  ('ERD6_modes',mass[:,0]),('A2_modes',mass[:,1])]:
        cut=torch.sort(z[~pos],descending=True).values[budget]
        pred=z>cut
        ranking[key]=dict(misses=int((pos&~pred).sum()),false_positives=int((~pos&pred).sum()),
                          miss_rate=float((~pred[pos]).float().mean()))
    result['first_late_5m_matched_fp']=ranking
    print(json.dumps(result,indent=2))
    (model/'proximity.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
