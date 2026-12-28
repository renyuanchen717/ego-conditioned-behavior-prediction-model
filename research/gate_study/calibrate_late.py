"""Fit temperatures on a fixed validation subset using recorded-plan proximity."""
from concurrent.futures import ProcessPoolExecutor
import json
import torch
from proximity import targets
from audit import load,root,out
from online.head import ModeHead,interpolate

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model=out/'residual_247'
    rank,offset=ModeHead(1).eval(),ModeHead(16).eval()
    rank.load_state_dict(load(model/'rank.pt'))
    offset.load_state_dict(load(model/'offset.pt'))
    chunks=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for r,a,plan in pool.map(targets,sorted((root/'candidate_study/val_predictions').glob('*.pt'))):
            f=r['features']
            keep=r['valid'].all(-1)
            fit=torch.tensor([int(s,16)%2==0 for s in r['scene']])
            gate=r['gate']
            base=torch.where(gate[:,None,None,None],r['30'],r['n'])
            base_p=torch.where(gate[:,None],r['p30'],r['pn'])
            a2=r['n']+interpolate(offset(f,a))
            logits=f[:,:,0]+rank(f,a).squeeze(-1)
            def hits(y):
                return ((y[:,:,50:]-plan[:,None,50:]).norm(dim=-1)<=5).any(-1)
            y=hits(r['gt'][:,None])[:,0]
            chunks.append([x[keep] for x in (fit,y,hits(base),base_p.clamp_min(1e-12).log(),hits(a2),logits)])
    fit,y,hb,lb,ha,la=[torch.cat(v) for v in zip(*chunks)]
    result={'calibration':int(fit.sum()),'evaluation':int((~fit).sum()),'event':'center separation <=5m at any sample 5.1-8.0s'}
    for name,h,l in [('P2',hb,lb),('P3',ha,la)]:
        values=[]
        for temp in [.5,.75,1.,1.25,1.5,2.,3.,4.]:
            score=((l/temp).softmax(-1)*h).sum(1)
            brier=(score-y.float()).square()
            values.append(dict(temperature=temp,fit=float(brier[fit].mean()),holdout=float(brier[~fit].mean())))
        result[name]=dict(selected=min(values,key=lambda v:v['fit']),grid=values)
    print(json.dumps(result,indent=2))
    (model/'late_calibration.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
