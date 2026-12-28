import json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from rank_features import feature_matrix

ROOT=Path(os.environ['RAD_OUTPUT'])
OUT=Path(__file__).resolve().parent/'train_features'
def extract(item):
    idx,scenes=item
    path=OUT/f'{idx:03}.pt'
    if path.exists():return
    features=[]; errors=[]; groups=[]
    for scene in scenes:
        x=torch.load(ROOT/'features'/scene[:2]/(scene+'.pt'),weights_only=True,map_location='cpu')
        if 'reason' in x:continue
        mask=x['reactor_mask'] & x['future_valid'].any(-1)
        n=int(mask.sum())
        if not n:continue
        native=x['native'][mask]; valid=x['future_valid'][mask]
        features.append(feature_matrix(native,x['native_prob'][mask],x['origin'][mask],x['yaw'][mask],
            x['types'][mask],x['ego_current'].expand(n,-1),x['ego_plan'].expand(n,-1,-1)))
        dist=(native-x['gt'][mask,None]).norm(dim=-1)
        errors.append((dist*valid[:,None]).sum(-1)/valid.sum(-1,keepdim=True))
        groups.extend([int(scene,16)%20==0]*n)
    tmp=path.with_suffix('.tmp')
    torch.save((torch.cat(features),torch.cat(errors),torch.tensor(groups)),tmp)
    tmp.replace(path)
if __name__=='__main__':
    torch.set_num_threads(1)
    scenes=[json.loads(l)['scene'] for l in (ROOT/'train.jsonl').open()]
    blocks=[(j//2000,scenes[j:j+2000]) for j in range(0,len(scenes),2000)]
    with ProcessPoolExecutor(max_workers=16) as pool:
        for i,_ in enumerate(pool.map(extract,blocks)):
            if i%10==0: print(i+1,'/',len(blocks),flush=True)
