"""Factual test. No refit. Separate operational cutoffs from ROC diagnostics."""
from risk_calibrate import read,targets,apply,hashes,json,np,out,WINDOWS

def score_summary(s,y,neg,cut):
    alarm=s>cut
    hit=alarm[y].sum()
    fp=alarm[neg].sum()
    # Interpolate between unique ROC points; this never determines an online threshold.
    order=np.argsort(-s,kind='stable')
    last=np.r_[s[order][1:]!=s[order][:-1],True]
    fpr=np.r_[0.,neg[order].cumsum()[last]/neg.sum()]
    tpr=np.r_[0.,y[order].cumsum()[last]/y.sum()]
    return dict(hit=int(hit),pos=int(y.sum()),miss=int(y.sum()-hit),fp=int(fp),neg=int(neg.sum()),
                recall=float(hit/y.sum()),fpr=float(fp/neg.sum()),
                roc_recall=np.interp([.005,.01,.02],fpr,tpr).tolist())

def calibration(y,s):
    bins=np.digitize(s,[.001,.005,.01,.02,.05,.1,.2,.4,.6,.8,.9])
    ece=sum(abs((s[bins==i]-y[bins==i]).sum()) for i in np.unique(bins))/len(s)
    return dict(brier=float(np.mean((s-y)**2)),ece=float(ece),mean=float(s.mean()),rate=float(y.mean()))

def paired(scene,mask,columns):
    _,idx=np.unique(scene[mask],return_inverse=True)
    n=idx.max()+1
    array=np.column_stack(columns)[mask]
    a=np.zeros((n,array.shape[1]+1))
    np.add.at(a,idx,np.column_stack([array,np.ones(len(idx))]))
    rng=np.random.default_rng(3407)
    samples=[]
    for _ in range(40):
        w=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(50)])
        sums=w@a
        samples.append(sums[:,:-1]/sums[:,-1:])
    return np.vstack([array.mean(0),np.percentile(np.concatenate(samples),[2.5,97.5],axis=0)]).T.tolist()

def main():
    cfg=json.loads((out/'frozen.json').read_text())
    assert cfg['weights']==hashes()
    data=read('test')
    results={}
    for w,win in WINDOWS.items():
        truth,eligible=targets(data,*win)
        rows={}
        results[w]=rows
        alarm={}
        scores={}
        for model in ['A4','A5']:
            c=cfg[w][model]
            for k,s in apply(data,model,win,c).items():
                key=model+'_'+k
                scores[key]=s
                assert np.isfinite(s).all()
                alarm[key]=s>c[k]['all_cut']
                row={'first':score_summary(s,truth,~truth,c[k]['all_cut']),
                     'eligible':score_summary(s,truth,eligible&~truth,c[k]['cut'])}
                if k=='top':
                    row['4m']=score_summary(s,truth,eligible&~truth,np.nextafter(np.float32(-4),np.float32(-5)))
                if k in ('top_cal','multi','mass'):row.update(calibration(truth,s))
                rows[key]=row
                print(w,key,*[round(100*row[m][v],3) for m in ['first','eligible'] for v in ['recall','fpr']],
                      round(row.get('brier',0),6),round(row.get('ece',0),6))
        assert truth.sum()=={'mid':537,'late':632}[w]
        if w=='late':
            assert rows['A5_top']['4m']['miss']==354 and rows['A4_top']['4m']['fp']==157
        pairs=[('A5_multi','A5_top'),('A5_multi','A5_top_cal'),('A5_multi','A4_multi'),('A4_multi','A4_top')]
        changes=[alarm[a].astype(float)-alarm[b] for a,b in pairs]
        rows['paired']={}
        for what,mask in [('recall',truth),('fpr',~truth)]:
            rows['paired'][what]={a+'-'+b:v for (a,b),v in zip(pairs,paired(data['scene'],mask,changes))}
        delta=[(scores[a]-truth)**2-(scores[b]-truth)**2 for a,b in pairs[1:3]]
        rows['paired']['brier']=paired(data['scene'],np.ones_like(truth),delta)
    (out/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':main()
