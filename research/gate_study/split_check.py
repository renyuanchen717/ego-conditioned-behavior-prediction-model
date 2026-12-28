"""Count scene-level selection and actual A2 target sampling independently."""
import json
from collections import Counter
from audit import root,out,load

seen=set()
report={}
for split in ('train','val','test'):
    rows=Counter()
    for line in (root/(split+'.jsonl')).open():
        d=json.loads(line)
        assert d['scene'] not in seen
        seen.add(d['scene'])
        rr=d['reactors']
        rows.update(scenes=1,has_pair=int(bool(rr)),pairs=len(rr),multi=int(len(rr)>1),
                    original_train=int(d['shard'].startswith('training/')))
        for u,t,r,i,j in rr:
            rows['outside_rule']+=int(r>1.000001 or i>j)
    if split=='test':
        meta=json.loads((out/'residual_247/heldout.json').read_text())
        rows.update(usable=meta['scenes'],reactor=meta['reactors'])
    else:
        for i,path in enumerate(sorted((out/split).glob('*.pt'))):
            d=load(path)
            mask=load(out/f'm2i_{i:03}.pt')['take'] if split=='val' else d['reactor'].new_ones(len(d['reactor']))
            r=d['reactor'][mask]
            scenes=[s for s,k in zip(d['scene'],mask.tolist()) if k]
            rows.update(usable=len(set(scenes)),reactor=int(r.sum()),bg=int((~r).sum()))
            if split=='train':
                fitted=[(s,a) for s,a in zip(scenes,r.tolist()) if (int(s,16)%(2**63-1))%10!=0]
                rows.update(fit_scenes=len(set(s for s,a in fitted)),fit_reactor=sum(a for s,a in fitted),
                            fit_bg=sum(not a for s,a in fitted))
    report[split]=dict(rows)
    print(split,rows,flush=True)
(out/'split_check.json').write_text(json.dumps(report,indent=2))
