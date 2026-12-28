"""Frozen ERD-6 and native error table on training or validation scenes, including non-reactors."""
import json, os, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from erd6.model import ERD6
from erd6.data import collate, model_inputs, AGENT_KEYS
root = Path(os.environ['RAD_OUTPUT'])
sys.path.append(str(root/'candidate_study'))
from rank_features import feature_matrix
AGENT_KEYS.add('learned_gate')
split = os.getenv('GATE_SPLIT','val')
assert split in ('train','val')
dest = root/'gate_study'/split
rows = [json.loads(l) for l in (root/f'{split}.jsonl').open()]

class Scenes:
    def __len__(self): return len(rows)
    def __getitem__(self,i):
        s = rows[i]['scene']
        x = torch.load(root/'features'/s[:2]/(s+'.pt'),map_location='cpu',weights_only=True)
        if 'reason' in x: return None
        assert x['scene_id']==s
        return x

def assemble(items):
    items=[x for x in items if x is not None]
    return collate(items) if items else None

def errors(traj, prob, gt, valid):
    d=(traj-gt[:,None]).norm(dim=-1)
    top=d[torch.arange(len(d),device=d.device),prob.argmax(1)]
    def avg(x,v):
        return (x*v).sum(-1)/v.sum(-1).clamp_min(1)
    terms=[]
    for h in (30,50,80):
        v=valid[:,:h]
        terms.extend([avg(top[:,:h],v),top[:,h-1],avg(d[:,:,:h],v[:,None]).amin(1),d[:,:,h-1].amin(1)])
    terms.extend(avg(top[:,i:j],valid[:,i:j]) for i,j in [(30,50),(50,80)])
    return torch.stack(terms,1)

@torch.inference_mode()
def run():
    dest.mkdir(exist_ok=True,parents=True)
    ck=torch.load(root/'run_30epochs/best.pt',map_location='cpu',weights_only=True)
    model=ERD6(dict(ck['config'],use_plan=True)).cuda().eval()
    model.load_state_dict(ck['model'])
    size=1024
    rank=int(os.getenv('GATE_RANK',0))
    stride=int(os.getenv('GATE_WORKERS',1))
    blocks=[i for i in range(rank,(len(rows)+size-1)//size,stride)
            if not (dest/f'{i:03}.pt').exists()]
    indices=[j for i in blocks for j in range(i*size,min(len(rows),(i+1)*size))]
    loader=DataLoader(torch.utils.data.Subset(Scenes(),indices),
                      batch_size=32,num_workers=8,collate_fn=assemble,pin_memory=True)
    parts=[]
    for i,batch in enumerate(loader):
        if batch is not None:
            x=model_inputs(batch,'cuda')
            pred=model(x)
            mask=batch['native_valid'] & batch['future_valid'].any(-1) & (batch['types']>=1) & (batch['types']<=3)
            if split=='train':
                # Cached agents are sorted by current distance, then track ID.
                bg=mask & ~batch['reactor_mask'] & batch['future_valid'].all(-1)
                mask &= batch['reactor_mask'] | (bg & (bg.long().cumsum(1)==1))
            b,a=mask.nonzero(as_tuple=True)
            m=mask.cuda()
            gt=batch['gt'][mask].cuda()
            v=batch['future_valid'][mask].cuda()
            n=x['native'][m]; p=x['native_prob'][m]
            feat=feature_matrix(n,p,x['origin'][m],x['yaw'][m],x['types'][m],x['ego_current'][b],x['ego_plan'][b])
            err=torch.stack([errors(n,p,gt,v), errors(pred['new'][m],pred['probability'][m],gt,v)],1)
            assert torch.isfinite(err).all() and torch.isfinite(feat).all()
            parts.append(dict(scene=[batch['scene_id'][j] for j in b.tolist()],
                uid=torch.tensor([int(batch['agent_ids'][j][k]) for j,k in zip(b.tolist(),a.tolist())]),
                typ=batch['types'][mask],reactor=batch['reactor_mask'][mask],valid=v.cpu(),
                features=feat.cpu(),agent=batch['agent_features'][mask],err=err.cpu()))
        if (i+1)%32==0 or i==len(loader)-1:
            out={k:torch.cat([x[k] for x in parts]) if k!='scene' else sum([x[k] for x in parts],[]) for k in parts[0]}
            path=dest/f'{blocks[i//32]:03}.pt'
            torch.save(out,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            print(path,len(out['scene']),int(out['reactor'].sum()),flush=True)
            parts=[]
if __name__=='__main__':run()
