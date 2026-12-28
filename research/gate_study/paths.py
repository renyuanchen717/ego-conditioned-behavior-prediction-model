"""Pack aligned trajectory labels for A1/A2 without recomputing frozen predictions."""
from concurrent.futures import ProcessPoolExecutor
import json
from audit import root, out, load
import torch

def pack(block):
    split,i,scenes=block
    path=out/('paths_'+split)/f'{i:03}.pt'
    if path.exists():
        return
    parts=[]
    for s in scenes:
        d=load(root/'features'/s[:2]/(s+'.pt'))
        if 'reason' in d:
            continue
        active=d['native_valid'] & d['future_valid'].any(-1) & (d['types']>=1) & (d['types']<=3)
        bg=active & ~d['reactor_mask'] & d['future_valid'].all(-1)
        ix=(active & (d['reactor_mask'] | (bg & (bg.long().cumsum(0)==1)))).nonzero().flatten()
        parts.append((torch.tensor([int(s,16)%(2**63-1)]*len(ix),dtype=torch.long),
                      torch.tensor([int(d['agent_ids'][j]) for j in ix.tolist()],dtype=torch.long),
                      d['native'][ix],d['gt'][ix],d['history_mask'][ix].all(-1)))
    data=dict(zip(['scene','uid','native','gt','history_ok'],[torch.cat(a) for a in zip(*parts)]))
    torch.save(data,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    torch.set_num_threads(1)
    jobs=[]
    for split in ('val','train'):
        (out/('paths_'+split)).mkdir(exist_ok=True)
        scenes=[json.loads(l)['scene'] for l in (root/(split+'.jsonl')).open()]
        jobs.extend((split,i//1024,scenes[i:i+1024]) for i in range(0,len(scenes),1024))
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i,_ in enumerate(pool.map(pack,jobs)):
            print(i+1,len(jobs),flush=True)
