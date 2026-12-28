"""Freeze two first-entry event models and validation cutoffs before test."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from risk_pack import out,hashes
from risk_score import torch,features,predict,WINDOWS

def targets(data,l,h):
    eligible=(data['gt'][:,:l]>4).all(1)
    return eligible&(data['gt'][:,l:h]<=4).any(1),eligible

def read(split):
    with np.load(out/(split+'.npz')) as d:
        return {k:d[k][d['full']] for k in d.files}

def fit(x,y):
    x=x.numpy().astype(float)
    mu=x.mean(0)
    sd=x.std(0).clip(.01)
    a=np.column_stack([(x-mu)/sd,np.ones(len(x))])
    def obj(w):
        f=a@w
        reg=w.copy()
        reg[-1]=0
        return np.logaddexp(0,f).sum()-y.astype(float)@f+2*reg@reg,a.T@(expit(f)-y)+4*reg
    r=minimize(obj,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
    assert r.success,r.message
    coef=r.x[:-1]/sd
    return np.r_[coef,r.x[-1]-mu@coef].tolist()

def budget(scores,neg,rate=.005):
    # Strict comparison excludes ties at cutoff, ensuring the validation budget.
    return float(np.sort(scores[neg])[::-1][int(neg.sum()*rate)])

def signals(data,model,win):
    dist,p=[torch.from_numpy(data[model+k]) for k in ('','_p')]
    l,h=win
    top,both=features(dist,p,l,h)
    gap=dist[...,l:h].amin(-1)
    return {'top':-gap.gather(1,p.argmax(1,keepdim=True))[:,0].numpy(),
            'mass':((gap<=4)*p).sum(1).numpy(),
            'any':-gap.amin(1).numpy()},dict(top_cal=top,multi=both)

def apply(data,model,win,config):
    scores,x=signals(data,model,win)
    for k,v in x.items():
        scores[k]=predict(v,torch.tensor(config[k]['params'])).numpy()
    return scores

def main():
    assert hashes()==json.loads((out/'hashes.json').read_text())
    train,val=read('train'),read('val')
    config={'weights':hashes(),'budget':.005}
    for w,win in WINDOWS.items():
        config[w]={}
        y,_=targets(train,*win)
        truth,eligible=targets(val,*win)
        for model in ['A4','A5']:
            _,x=signals(train,model,win)
            c={k:{'params':fit(v,y)} for k,v in x.items()}
            for k,s in apply(val,model,win,c).items():
                cutoff=budget(s,eligible&~truth)
                alert=s>cutoff
                c.setdefault(k,{}).update(cut=cutoff,all_cut=budget(s,~truth),recall=float(alert[truth].mean()),
                    fpr=float(alert[eligible&~truth].mean()),overall_fpr=float(alert[~truth].mean()))
            config[w][model]=c
            print(w,model,int(y.sum()),int(truth.sum()),{k:round(a['recall'],3) for k,a in c.items()})
    (out/'frozen.json').write_text(json.dumps(config,indent=2))
if __name__=='__main__':main()
