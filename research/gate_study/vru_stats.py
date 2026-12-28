"""Exploratory paired intervals against A4 within each vulnerable road user class."""
from pathlib import Path
import os,json
import numpy as np
p=Path(os.environ['RAD_OUTPUT'])/'gate_study/vru_v1'
d=np.load(p/'test_errors.npz')
stats=json.loads((p/'test.json').read_text())
rng=np.random.default_rng(3407)
results={}
for typ in (2,3):
    sel=d['types']==typ
    scene,idx=np.unique(d['scene'][sel],return_inverse=True)
    sums=np.zeros((len(scene),28))
    np.add.at(sums,idx,np.nan_to_num(np.column_stack([d['base'][sel],d['new'][sel]])))
    w=np.stack([np.bincount(rng.integers(len(scene),size=len(scene)),minlength=len(scene)) for _ in range(5000)])
    z=w@sums
    ci=np.percentile(100*(1-z[:,14:]/z[:,:14]),[2.5,97.5],axis=0)
    results[typ]=dict(zip(stats['all'],ci.T.tolist()))
    print(typ,len(scene),[(k,np.round(results[typ][k],2)) for k in ('ADE3','ADE5','ADE8','FDE8','ADE3_5')])
(p/'intervals.json').write_text(json.dumps(results,indent=2))
