import sys
import os
from pathlib import Path
sys.path.insert(0,os.environ['NDPNET_ROOT'])
import torch
import torch.distributed as dist
from losses import NLLLoss,FocalLoss
from losses.motion_consistency_loss import compute_pose_dynamic_loss,compute_head_dynamic_loss
import importlib.util
_spec=importlib.util.spec_from_file_location('erd_native_metric_utils',str(Path(os.environ['NDPNET_ROOT'])/'metrics/utils.py'))
_native_utils=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_native_utils)
is_match=_native_utils.is_match
class NativeLoss:
 def __init__(self):
  self.nll=NLLLoss(component_distribution=['laplace','laplace'],reduction='none')
  self.focal=FocalLoss(alpha=-1,gamma=2.,reduction='none')
 def __call__(self,out,y,distributed=False):
  mask=y['reactor_mask']&y['future_valid'].any(-1)
  # Explicitly select reactor rows; unrelated context cannot enter any denominator.
  gt=torch.cat([y['gt'][mask],y['gt_heading'][mask][...,None]],-1)
  valid=y['future_valid'][mask]
  # Preserve native heading labels for exact motion-loss semantics; all regression terms use valid masks.
  prop=torch.cat([out['proposal'][mask],out['scale_proposal'][mask]],-1)
  ref=torch.cat([out['new'][mask],out['scale_refine'][mask]],-1)
  logits=out['logits'][mask];typ=y['types'][mask];vel=y['gt_abs_velocity'][mask]
  current=y['native_current_velocity'][mask]
  n=len(gt)
  best=((ref[...,:2]-gt[:,None,:,:2]).norm(dim=-1)*valid[:,None]).sum(-1).argmin(-1)
  ix=torch.arange(n,device=gt.device);bp=prop[ix,best];br=ref[ix,best]
  clsvalid=valid[:,[29,49,79]].all(-1)
  ct=torch.zeros_like(logits);ct[ix,best]=1
  with torch.no_grad():
   ignore=is_match(ref[...,:2],gt[...,:2],gt[...,-1],current).bool()
   ignore[ix,best]=False
  cm=clsvalid[:,None]&~ignore
  counts=torch.cat([valid.sum(0).float(),cm.sum().reshape(1).float(),(typ==1).sum().reshape(1).float()])
  total=counts.clone();world=1
  if distributed:
   dist.all_reduce(total);world=dist.get_world_size()
  def reg(pred):
   num=(self.nll(pred,gt[...,:2]).sum(-1)*valid).sum(0)
   return (world*num/total[:80].clamp_min(1)).mean()
  rp=reg(bp);rr=reg(br);cl=10*world*(self.focal(logits,ct)*cm).sum()/total[80].clamp_min(1)
  # Exact local NDPNet motion losses and checkpoint settings, including documented legacy output_head=False behavior.
  if n:
   pose=compute_pose_dynamic_loss(br,gt,vel,valid,80,11,n,gt.device,2,.1,.5,typ)
   head=compute_head_dynamic_loss(br,gt,valid,80,n,gt.device,2,False,.1,typ)
   ratio=world*counts[81].clamp_min(1)/total[81].clamp_min(1)
   pose=pose*ratio;head=head*ratio
  else:pose=ref.sum()*0;head=ref.sum()*0
  zero=sum(v.sum()*0 for k,v in out.items() if torch.is_tensor(v))
  parts=dict(propose_nll=rp,refine_nll=rr,focal=cl,pose=pose,head=head)
  return sum(parts.values())+zero,parts


