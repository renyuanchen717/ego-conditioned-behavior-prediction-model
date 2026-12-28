"""Exploratory scene-wise cross-fitting on validation only. No test access."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from audit import load, out, root

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode=nn.Sequential(nn.Linear(54,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(195,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,3))

    def forward(self, features, agent, prior):
        z=self.mode(features)
        return self.head(torch.cat([z.mean(1),z.amax(1),agent,prior],1))

def data(n):
    rows=[]
    labels={r['scene']:{u:max(a,b)-r['anchor'] for u,_,_,a,b in r['reactors']}
            for r in map(json.loads,(root/'val.jsonl').open())}
    old={}
    for path in sorted((root/'candidate_study/val_predictions').glob('*.pt')):
        r=load(path)
        old.update(zip(zip(r['scene'],r['id']),r['gate'].tolist()))
    for i in range(n):
        r=load(out/'val'/f'{i:03}.pt')
        p=load(out/f'm2i_{i:03}.pt')
        keep=p['take']
        keys=[(r['scene'][j],int(r['uid'][j])) for j in keep.nonzero().flatten().tolist()]
        d={k:v[keep] for k,v in r.items() if k!='scene'}
        d.update(prob=p['prob'][keep],scene=torch.tensor([int(s,16)%(2**63-1) for s,u in keys]),
                 late=torch.tensor([labels[s].get(u,0)>50 for s,u in keys]),
                 baseline=torch.tensor([old.get(key,False) for key in keys]))
        rows.append(d)
    return {k:torch.cat([d[k] for d in rows]).cuda() for k in rows[0]}

def fit(d,kind,train,fold,path):
    torch.manual_seed(3407+fold)
    net=Gate().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    f=d['features'].clone()
    if kind=='G4':f[:,:,22:]=0
    prior=d['prob'] if kind=='G6' else torch.zeros_like(d['prob'])
    e=d['err'][:,:,[0,4,8]]
    scale=e[train,0].mean(0).clamp_min(.01)
    y=(e[:,0]-e[:,1])/scale
    ids=train.nonzero().flatten()
    for epoch in range(12):
        for idx in ids[torch.randperm(len(ids),device='cuda')].split(1024):
            pred=net(f[idx],d['agent'][idx],prior[idx])
            loss=nn.functional.smooth_l1_loss(pred,y[idx],beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    torch.save(dict(model=net.state_dict(),scale=scale,fold=fold,kind=kind),path/f'{kind}_{fold}.pt')
    with torch.no_grad():
        return (net(f,d['agent'],prior)*f.new_tensor([.30,.35,.35])).sum(1)

def metrics(d,gate,m):
    v=d['valid'][m]
    e=d['err'][m].gather(1,gate[m,None,None].long().expand(-1,1,14))[:,0]
    r=dict(n=len(e),active=int(gate[m].sum()))
    for i,h in enumerate((30,50,80)):
        for j,key in enumerate(('ADE','FDE','minADE','minFDE')):
            ok=v[:,h-1] if j%2 else v[:,:h].any(1)
            r[f'{key}{h//10}']=float(e[ok,i*4+j].mean())
    for i,(a,b) in enumerate(((30,50),(50,80))):
        r[f'ADE{a//10}_{b//10}']=float(e[v[:,a:b].any(-1),12+i].mean())
    return r

def run(n):
    path=out/f'pilot_{n}'
    path.mkdir(exist_ok=True)
    d=data(n)
    prob=d['prob']; ok=prob[:,0]>=0
    m2i=(prob.argmax(1)==0)&ok
    r=d['reactor']
    print('panel, reactors, supported, baseline differences',len(r),int(r.sum()),int(ok.sum()),int(((m2i!=d['baseline'])&r).sum()))
    gates={'G0':torch.zeros_like(ok),'G1':ok,'G2':m2i}
    scores={k:torch.zeros_like(prob[:,0]) for k in ['G3','G4','G5','G6']}
    scores['G3']=prob[:,0]
    folds=d['scene']%5
    thresholds={}
    for fold in range(5):
        test=folds==fold
        tune=(folds==(fold+1)%5)&ok
        train=~(test|tune)&ok
        assert not (train&test).any()
        for k in scores:
            score=scores[k] if k=='G3' else fit(d,k,train,fold,path)
            scores[k][test]=score[test]
            # Match M2I activation rate on the separate calibration fold.
            cut=torch.quantile(score[tune],1-m2i[tune].float().mean())
            thresholds[f'{k}_{fold}']=float(cut)
            gates.setdefault(k,torch.zeros_like(ok))[test]=(score[test]>=cut)&ok[test]
        print('completed fold',fold,flush=True)
    groups={'all':torch.ones_like(ok),'reactors':r,'background':~r,'late_proxy':d['late']}
    groups.update({f'type_{t}':r&(d['typ']==t) for t in [1,2,3]})
    results={name:{k:metrics(d,g,m) for k,g in gates.items()} for name,m in groups.items()}
    results.update(thresholds=thresholds,scenes=len(d['scene'].unique()),supported=int(ok.sum()),
                   m2i_replay_disagreements=int(((m2i!=d['baseline'])&r).sum()))
    (path/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    torch.save(dict(gates=gates,scores=scores,**{k:d[k] for k in ['scene','uid','err','valid','reactor','late','typ','prob']}),path/'paired.pt')
    for name in ('all','reactors','background','late_proxy'):
        print(name)
        for k,a in results[name].items():
            print(k,a['n'],a['active'],*[round(a[j],4) for j in ['ADE3','ADE5','ADE8','FDE8','ADE5_8']])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--blocks',type=int,default=31)
    run(parser.parse_args().blocks)
