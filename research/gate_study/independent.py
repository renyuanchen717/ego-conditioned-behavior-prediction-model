"""Train with the WOMD train manifest and evaluate on the separate validation panel."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from study import Gate, data, metrics
from audit import root, out, load
from compare import evaluate

def join(d, paths):
    for key in ('scene','uid'):
        assert torch.equal(d[key],paths[key]), key
    d.update(paths)
    return d

def batches(split, num):
    for i in range(num):
        f=f'{i:03}.pt'
        paths=load(out/f'paths_{split}'/f)
        if split=='train':
            d=load(out/split/f)
            d['scene']=torch.tensor([int(s,16)%(2**63-1) for s in d['scene']])
            yield join(d,paths)
        else:
            yield paths

def read(num,trajectories=False):
    keys=['scene','uid','features','agent','valid','err','reactor','history_ok','typ']
    if trajectories:
        keys+=['native','gt']
    train={k:[] for k in keys}
    for b in batches('train',num):
        for k in keys:
            train[k].append(b[k])
    train={k:torch.cat(v).cuda() for k,v in train.items()}
    val=data(31)
    pieces=list(batches('val',31))
    paths={k:torch.cat([d[k] for d in pieces]).cuda() for k in pieces[0]}
    join(val,paths)
    assert not set(train['scene'].tolist()).intersection(val['scene'].tolist())
    assert torch.equal(val['baseline'][val['reactor']],(val['prob'].argmax(1)==0)[val['reactor']] & (val['prob'][val['reactor'],0]>=0))
    print('train, validation targets',len(train['uid']),len(val['uid']),flush=True)
    return train,val

def scores(net,d,kind):
    parts=[]
    with torch.inference_mode():
        for f,a in zip(d['features'].split(8192),d['agent'].split(8192)):
            if kind=='G4':
                f=f.clone()
                f[:,:,22:]=0
            y=net(f,a,a.new_zeros(len(a),3))
            parts.append(y.mean(1) if kind=='relation' else y@a.new_tensor([.3,.35,.35]))
    return torch.cat(parts)

def train_gate(t,v,kind,path):
    torch.manual_seed(3407)
    net=Gate().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    # Hold out entire training scenes to calibrate the routing budget.
    cal=(t['scene']%10==0)&t['history_ok']
    ids=((t['scene']%10!=0)&t['history_ok']).nonzero().flatten()
    e=t['err'][:,:,[0,4,8]]
    scale=e[ids,0].mean(0).clamp_min(.01)
    y=(e[:,0]-e[:,1])/scale
    for epoch in range(12):
        for idx in ids[torch.randperm(len(ids),device='cuda')].split(2048):
            f=t['features'][idx]
            if kind=='G4':
                f[:,:,22:]=0
            pred=net(f,t['agent'][idx],f.new_zeros(len(f),3))
            if kind=='relation':
                loss=F.binary_cross_entropy_with_logits(pred.mean(1),t['reactor'][idx].float())
            else:
                loss=F.smooth_l1_loss(pred,y[idx],beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (0,5,11):
            print(kind,epoch+1,float(loss),flush=True)
    net.eval()
    c=scores(net,{k:t[k][cal] for k in ['agent','features']},kind)
    # Pre-specified activation fractions of eligible targets in the training holdout.
    cuts={str(rate):float(torch.quantile(c,1-rate)) for rate in (.3,.5,.6,.7,.8,.9)}
    torch.save(dict(kind=kind,model=net.state_dict(),cuts=cuts,scale=scale,train=len(ids),cal=int(cal.sum())),path/f'{kind}.pt')
    return scores(net,v,kind),cuts

def summary(v,gates):
    r=v['reactor']
    groups={'all':torch.ones_like(r),'reactors':r,'background':~r,'late_proxy':v['late']}
    groups.update({f'type_{i}':r&(v['typ']==i) for i in [1,2,3]})
    return {g:{k:metrics(v,a,m) for k,a in gates.items()} for g,m in groups.items()}

def run(num):
    path=out/f'independent_{num}'
    path.mkdir(exist_ok=True)
    t,v=read(num)
    prob=v['prob']
    ok=prob[:,0]>=0
    gates={'G0':torch.zeros_like(ok),'G2':(prob.argmax(1)==0)&ok}
    values={}
    for name in ('G4','G5','relation'):
        s,cuts=train_gate(t,v,name,path)
        values[name]=s
        for rate,cut in cuts.items():
            # Evaluated without M2I even for eligibility.
            gates[name if rate=='0.7' else name+'_'+rate]=(s>=cut)&v['history_ok']
        gates[name+'_common']=(s>=cuts['0.7'])&ok
    result=summary(v,gates)
    result['counts']=dict(training=len(t['uid']),training_scenes=len(t['scene'].unique()),
                          validation=len(v['uid']),validation_scenes=len(v['scene'].unique()),
                          support_mismatch=int((ok!=v['history_ok']).sum()))
    (path/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    torch.save(dict(gates=gates,scores=values,**{k:v[k] for k in ['scene','uid','err','valid','reactor','late','typ','prob']}),path/'paired.pt')
    evaluate(path,[('G4','G2'),('G5','G2'),('G5','G4'),('relation','G2')])
    for g in ['all','reactors','background','late_proxy']:
        for k in ['G0','G2','G4','G5','relation']:
            a=result[g][k]
            print(g,k,a['active'],*[round(a[j],5) for j in ['ADE3','ADE5','ADE8','FDE8','ADE5_8']])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--blocks',type=int,default=247)
    run(ap.parse_args().blocks)
