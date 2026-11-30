from pathlib import Path
import sys,torch,numpy as np
from ego_inputs import build_inputs
import os
import bootstrap
from erd6.model import ERD6
from m2i_live import RelationPredictor
class EForecast:
 def __init__(self):
  ck=torch.load(os.environ.get('ERD6_CHECKPOINT',str(bootstrap.REPO/'checkpoints/erd6/conditional_best.pt')),map_location='cpu',weights_only=False)
  self.model=ERD6(dict(ck['identity']['config']['model'],use_plan=True)).cuda().eval().requires_grad_(False);self.model.load_state_dict(ck['model'],strict=True)
  self.backbone_hash=ck['identity']['backbone_hash'];self.relation=RelationPredictor(os.environ['M2I_CHECKPOINT']);self.last={}
 @torch.inference_mode()
 def prepare(self,f,ctx,target_ids,api,ego,origin):
  self.relations=self.relation.predict(ctx,target_ids,api,ego,origin)
  self.last=dict(ids=target_ids,classes=self.relations['classes'].tolist(),probability=self.relations['probability'].tolist(),reactors=[u for u,g in zip(target_ids,self.relations['ego_influencer']) if g],unsupported=[u for u,g in zip(target_ids,self.relations['unsupported_fallback']) if g],checkpoint=self.relation.checkpoint_hash)
 @torch.inference_mode()
 def predict(self,f,plans,ctx,target_ids):
  assert f['metadata']['checkpoint_hash']==self.backbone_hash
  index=torch.tensor([f['metadata']['track_ids'].index(u) for u in target_ids],device='cuda')
  native=f['mu'].cuda().index_select(0,index);pn=f['log_w'].exp().cuda().index_select(0,index);choice=pn.argmax(-1)
  native_top=native[torch.arange(len(index),device='cuda'),choice]
  result=native_top[None].expand(len(plans),-1,-1,-1).clone();choices=choice[None].expand(len(plans),-1).clone()
  gate=torch.tensor(self.relations['ego_influencer'],device='cuda')
  if gate.any():
   x,kept=build_inputs(f,ctx,plans[0]);sel=torch.tensor([kept.index(u) for u in target_ids],device='cuda')
   for start in range(0,len(plans),2):
    n=min(2,len(plans)-start);b={k:v[None].expand(n,*v.shape).cuda() for k,v in x.items()};b['ego_plan']=plans[start:start+n,:,:2].cuda()
    y=self.model(b);mu=y['new'].index_select(1,sel);p=y['probability'].index_select(1,sel);pick=p.argmax(-1)
    top=mu.gather(2,pick[...,None,None,None].expand(-1,-1,1,80,2)).squeeze(2)
    result[start:start+n,gate]=top[:,gate];choices[start:start+n,gate]=pick[:,gate]
  assert torch.equal(result[:,~gate],native_top[None,:,].expand(len(plans),-1,-1,-1)[:,~gate])
  return result.cpu().numpy(),choices.cpu().tolist()
