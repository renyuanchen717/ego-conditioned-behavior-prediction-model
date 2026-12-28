"""Verify cached reactor predictions and count valid background coverage."""
import json, os
from pathlib import Path
import torch

root=Path(os.environ['RAD_OUTPUT'])
out=root/'gate_study'
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
def main():
    gates={}
    for p in sorted((root/'candidate_study/val_predictions').glob('*.pt')):
        z=load(p)
        gates.update({(s,u):g for s,u,g in zip(z['scene'],z['id'],z['gate'].tolist())})
    seen=set()
    masks=[]; errors=[]; flags=[]; bg=0; n=0
    files=sorted((out/'val').glob('*.pt'))
    assert len(files)==31
    for p in files:
        d=load(p)
        n+=len(d['scene'])
        bg+=int((~d['reactor'] & d['valid'].all(-1)).sum())
        idx=d['reactor'].nonzero().flatten()
        keys=[(d['scene'][i],int(d['uid'][i])) for i in idx.tolist()]
        flags.extend(gates[k] for k in keys)
        seen.update(keys)
        errors.append(d['err'][idx])
        masks.append(d['valid'][idx])
    assert seen==set(gates) and len(flags)==len(gates)
    err=torch.cat(errors)
    valid=torch.cat(masks)
    route=torch.tensor(flags)
    res=dict(targets=n,reactors=len(seen),scenes=len({s for s,u in seen}),full_background=bg,routed=int(route.sum()))
    for name,mask in [('all',torch.ones_like(route)),('on',route),('off',~route)]:
        r={}
        for h,k in [(30,0),(50,4),(80,8)]:
            m=mask & valid[:,:h].any(-1)
            e=err[m,:,k]
            r[str(h)]={'count':len(e),'native':e[:,0].mean().item(),'conditional':e[:,1].mean().item(),
                       'm2i':e.gather(1,route[m,None].long()).mean().item(),'oracle_top1_branch':e.amin(1).mean().item(),
                       'conditional_win':(e[:,1]<e[:,0]).float().mean().item()}
        res[name]=r
    print(json.dumps(res,indent=2))
    (out/'audit.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
