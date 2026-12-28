"""Exploratory scene bootstrap, differences in meters and percentage points."""
import json,os
from pathlib import Path
import torch
import numpy as np

def main():
    root=Path(os.environ['RAD_OUTPUT'])/'gate_study/lanes_v1'
    d=torch.load(root/'shared_pairs.pt',map_location='cpu',weights_only=True)
    scenes,i=np.unique(d['scene'].numpy(),return_inverse=True)
    n=len(scenes)
    b,h=d['rows']['base']
    full=d['full'].numpy()
    report={}
    for name in ['static','map_0.07']:
        a,k=d['rows'][name]
        diff=(a-b).numpy()
        assert torch.equal(a.isnan(),b.isnan())
        flags=(k.float()-h.float()).numpy()*100
        flags[~full]=np.nan
        x=np.column_stack([diff,flags])
        z=np.zeros((n,2*x.shape[1]))
        np.add.at(z,i,np.column_stack([np.nan_to_num(x),np.isfinite(x)]))
        def avg(t):
            v,c=np.split(t,2,axis=-1)
            return v/c
        rng=np.random.default_rng(3407)
        samples=[]
        for _ in range(40):
            w=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(50)])
            samples.append(avg(w@z))
        ci=np.percentile(np.vstack(samples),[2.5,97.5],axis=0)
        keys=[m+str(t) for t in (3,5,8) for m in ('ADE','FDE','minADE','minFDE')]+['ADE3_5','ADE5_8','behavior_pp','geo_pp','joint_pp']
        report[name]=dict(zip(keys,np.column_stack([avg(z.sum(0)),ci.T]).tolist()))
    (root/'lane_intervals.json').write_text(json.dumps(report,indent=2))
    print(n,report['static'])

if __name__=='__main__':main()
