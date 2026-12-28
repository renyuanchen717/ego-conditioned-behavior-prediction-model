"""Paired scene-level uncertainty for selected joint test run."""
from pathlib import Path
import json,os
import numpy as np
p=Path(os.environ['RAD_OUTPUT'])/'gate_study/joint_v1'
d=np.load(p/'test_errors.npz')
stats=json.loads((p/'test.json').read_text())
ids,idx=np.unique(d['scene'],return_inverse=True)
b=d['base']
a=d['new']
m=d['full']
z=np.zeros((len(ids),32))
np.add.at(z[:,:28],idx,np.nan_to_num(np.column_stack([b,a])))
np.add.at(z[:,28:],idx[m],np.column_stack([d['new_flags']*1.-d['old_flags'],np.ones(m.sum())]))
def metrics(v):
    return np.column_stack([1-v[:,14:28]/v[:,:14],v[:,28:31]/v[:,31:]])*100
gen=np.random.default_rng(3407)
draws=[]
for i in range(40):
    w=np.stack([np.bincount(gen.integers(len(ids),size=len(ids)),minlength=len(ids)) for _ in range(50)])
    draws.append(metrics(w@z))
q=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
res=dict(zip(list(stats['all'])+['behavior_pp','geometry_pp','both_pp'],np.column_stack([metrics(z.sum(0,keepdims=True)).T,q.T]).tolist()))
(p/'intervals.json').write_text(json.dumps(res,indent=2))
for k,v in res.items():print(k,*np.round(v,3))
