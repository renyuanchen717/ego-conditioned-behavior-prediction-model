import sys,json,functools
from pathlib import Path
import torch

from interaction_k12.data import collate as original_collate,AGENT_KEYS,model_inputs
AGENT_KEYS.update({'reactor_mask','gt_heading','gt_abs_velocity','native_current_velocity'})
import os
R=Path(os.environ['ERD6_DATA_ROOT'])
@functools.lru_cache(maxsize=8)
def label_load(p):return torch.load(p,map_location='cpu',weights_only=True)
class Dataset(torch.utils.data.Dataset):
 def __init__(self,split):
  self.rows=[json.loads(l) for l in (R/f'{split}.jsonl').read_text().splitlines()]
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];x=torch.load(r['path'],map_location='cpu',weights_only=True)
  y=label_load(r['labels_path']);lookup={str(u):j for j,u in enumerate(y['agent_ids'])};idx=[lookup[str(u)] for u in x['agent_ids']]
  x['reactor_mask']=torch.tensor([str(u) in r['reactor_ids'] for u in x['agent_ids']])&x['target_mask']&x['current_valid']&~x['ego_role']
  yaw=x['yaw'];heading=y['heading'][idx,11:]-yaw[:,None]
  x['gt_heading']=torch.atan2(heading.sin(),heading.cos())
  x['gt_abs_velocity']=y['velocity'][idx].float()
  x['native_current_velocity']=y['velocity'][idx,10].float()
  return x
def collate(x):return original_collate(x)
def targets(batch,device):
 return {k:batch[k].to(device) for k in ['gt','future_valid','target_mask','reactor_mask','gt_heading','gt_abs_velocity','native_current_velocity','types']}
