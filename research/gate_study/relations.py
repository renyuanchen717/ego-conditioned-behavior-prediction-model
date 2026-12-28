"""Paired routing panel. All reactors plus nearest fully labelled background target."""
import os, sys, json
from pathlib import Path
import numpy as np
import torch
root=Path(os.environ['RAD_OUTPUT'])
sys.path.insert(0,str(root/'m2i_relation'))
from train_relation import Pairs, RelationPredictor, utils
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fast_relation import FastRelation
out=root/'gate_study'
manifest={r['scene']:r for r in map(json.loads,(root/'val.jsonl').open())}

def group(items):
    return [(i,x) for i,x in items if x is not None]

class Indexed(Pairs):
    def __getitem__(self,i):
        item=super().__getitem__(i)
        if item is not None:
            item[0].pop('image',None)  # relation forward only reads vectors and spans
        return i,item

def panel(block):
    d=torch.load(block,weights_only=True)
    take=d['reactor'].clone()
    distance=d['features'][:,0,17:19].norm(dim=-1)
    best={}
    for i in (~take & d['valid'].all(-1)).nonzero().flatten().tolist():
        s=d['scene'][i]
        if s not in best or distance[i]<distance[best[s]]: best[s]=i
    take[list(best.values())]=True
    records={1:[],2:[],3:[]}
    for i in take.nonzero().flatten().tolist():
        r=manifest[d['scene'][i]]
        pair=sorted([r['ego'],int(d['uid'][i])])
        records[int(d['typ'][i])].append(dict(r,pair=pair,label=pair.index(r['ego']),idx=i))
    return records,take

def run():
    networks={}
    for typ,name in enumerate(['pair_vv','pair_vp','pair_vc'],1):
        path=Path(os.environ['M2I_CHECKPOINT']) if typ==1 else root/'m2i_relation'/name/'best.pt'
        net=FastRelation(path,skip_unused_raster=True,packed=True)
        net.args.other_params=[name if k=='pair_vv' else k for k in net.args.other_params]
        networks[typ]=net
    for block in sorted((out/'val').glob('*.pt'))[int(os.getenv('START',0)):int(os.getenv('END',4)):int(os.getenv('STRIDE',1))]:
        file=out/('m2i_'+block.name)
        if file.exists(): continue
        data,take=panel(block)
        prob=torch.full((len(take),3),-1.)
        for typ,records in data.items():
            net=networks[typ]; utils.args=net.args
            loader=torch.utils.data.DataLoader(Indexed(records,net.args),batch_size=32,num_workers=5 if typ==1 else 1,collate_fn=group)
            for batch in loader:
                if not batch:continue
                p=[net.probabilities([x[0]])[0] for _,x in batch]
                for (i,(_,j)),v in zip(batch,p):
                    prob[records[i]['idx']]=torch.from_numpy(v[[j,1-j,2]])
            print(block.name,typ,len(records),int((prob[:,0]>=0).sum()),flush=True)
        torch.save(dict(take=take,prob=prob),file.with_suffix('.tmp'))
        file.with_suffix('.tmp').replace(file)
if __name__=='__main__':run()
