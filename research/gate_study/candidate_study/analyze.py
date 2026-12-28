import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ranker import Ranker, BASE_DIM, OUT

def geometry(paths, score, gt, valid):
    dist=(paths-gt[:,None]).norm(dim=-1)
    ade=(dist*valid[:,None]).sum(-1)/valid.sum(-1,keepdim=True)
    fde=dist[:,:,-1].masked_fill(~valid[:,None,-1],float('nan'))
    ep=paths[:,:,-1]; err=ep.mean(1)-gt[:,-1]
    err[~valid[:,-1]]=float('nan')
    i,j=torch.triu_indices(6,6,1)
    top=score.argmax(-1,keepdim=True)
    return dict(ade=ade.min(1).values,fde=fde.min(1).values,topade=ade.gather(1,top)[:,0],
                topfde=fde.gather(1,top)[:,0],spread=(ep[:,i]-ep[:,j]).norm(dim=-1).mean(1).masked_fill(~valid[:,-1],float('nan')),
                bias=err.norm(dim=1),lon=err[:,0],lat=err[:,1],abslon=err[:,0].abs(),abslat=err[:,1].abs()),(ade,fde)

@torch.inference_mode()
def target_metrics():
    scorers={}
    for name in ('control','plan'):
        m=Ranker(54);m.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu')['model'])
        scorers[name]=m.eval()
    chunks=[]
    for p in sorted((OUT/'val_predictions').glob('*.pt')):
        r=torch.load(p,weights_only=True)
        gate=r['gate']; types=r['type']
        frame=dict(scene=r['scene'],id=r['id'],gate=gate.numpy(),type=types.numpy())
        sets={}
        for name in ('n','30','36'):
            paths=r[name] if name=='n' else torch.where(gate[:,None,None,None],r[name],r['n'])
            prob=r['p'+name] if name=='n' else torch.where(gate[:,None],r['p'+name],r['pn'])
            res,sets[name]=geometry(paths,prob,r['gt'],r['valid'])
            frame.update({name+'_'+k:v.numpy() for k,v in res.items()})
            if name!='n':
                for k,errors,ne in zip(('ade','fde'),sets[name],sets['n']):
                    native=ne.amin(1); cond=errors.amin(1)
                    frame[name+'_union_'+k]=torch.minimum(native,cond).numpy()
                    gap=cond-native
                    frame[name+'_cond_win_'+k]=torch.where(gap.isfinite(),(gap < -1e-6).float(),gap).numpy()
                    frame[name+'_native_win_'+k]=torch.where(gap.isfinite(),(gap > 1e-6).float(),gap).numpy()
        for name,m in scorers.items():
            x=r['features'].clone()
            if name=='control':x[:,:,BASE_DIM:]=0
            idx=torch.where(gate,m(x).argmax(1),r['pn'].argmax(1))
            for k,dist in zip(('ade','fde'),sets['n']):
                frame[name+'_top'+k]=dist.gather(1,idx[:,None])[:,0].numpy()
        chunks.append(pd.DataFrame(frame))
    df=pd.concat(chunks,ignore_index=True)
    assert not df.duplicated(['scene','id']).any()
    return df

def summarize(df):
    metrics=[c for c in df.columns if c not in ('scene','id','gate','type')]
    pairs=[('30','n',k) for k in ('ade','fde','spread','bias','lon','lat','abslon','abslat','topade','topfde')]
    pairs += [('36','n',k) for k in ('ade','fde','spread','bias','topade','topfde')]
    pairs += [(a,b,k) for a,b in [('plan','n'),('control','n'),('plan','control'),('plan','30'),('plan','36')] for k in ('topade','topfde')]
    pairs += [(a+'_union',b,k) for a in ('30','36') for b in ('n',a) for k in ('ade','fde')]
    summary={}
    for group,sub in [('all',df),('gated',df[df.gate])]+[(str(t),df[df.gate & (df.type==t)]) for t in (1,2,3)]:
        code,scenes=pd.factorize(sub.scene); rng=np.random.default_rng(3407)
        diffs=np.column_stack([sub[a+'_'+k]-sub[b+'_'+k] for a,b,k in pairs]).astype(float)
        sums=np.zeros((len(scenes),len(pairs)));cnt=np.zeros_like(sums)
        np.add.at(sums,code,np.nan_to_num(diffs));np.add.at(cnt,code,np.isfinite(diffs))
        boot=[]
        for _ in range(20):
            weights=rng.multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=50)
            boot.append((weights@sums)/(weights@cnt))
        lower,upper=np.quantile(np.concatenate(boot),[.025,.975],axis=0)
        cis={f'{a}-{b}/{k}':[float(np.nanmean(diffs[:,i])),float(lower[i]),float(upper[i])] for i,(a,b,k) in enumerate(pairs)}
        summary[group]=dict(n=len(sub),endpoints=int(sub.n_fde.count()),scenes=len(scenes),
                            mean=sub[metrics].mean().to_dict(),paired=cis)
    return summary

if __name__=='__main__':
    torch.set_num_threads(1)
    df=target_metrics()
    prior=json.loads((OUT.parent/'run_30epochs/val_30.json').read_text())
    assert len(df)==prior['reactors'] and df.scene.nunique()==prior['scenes']
    assert abs(df.n_ade.mean()-prior['metrics']['micro/NDPNet/8s/minADE']['mean'])<1e-5
    df.to_csv(OUT/'per_target.csv.gz',index=False)
    (OUT/'results.json').write_text(json.dumps(summarize(df),indent=2,allow_nan=False))
