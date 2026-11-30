"""Deployment routing only accepts predicted pair relations, never offline supervision."""
import torch
@torch.no_grad()
def route(frozen_trajectories,frozen_probabilities,conditional,relation_classes,conditioning_ids,target_ids,confidence=None,threshold=0.):
 """Official M2I ordering: 0 smaller-ID influencer, 1 larger-ID influencer, 2 none.
 Inputs relation_classes/confidence must come from an inference-time predictor.
 Unsupported/unknown (-1) and self-pairs always fall back to frozen NDPNet.
 """
 e=conditioning_ids[...,None].expand_as(target_ids)
 gate=((relation_classes==0)&(e<target_ids))|((relation_classes==1)&(e>target_ids))
 gate=gate&(e!=target_ids)
 if confidence is not None:gate=gate&(confidence>=threshold)
 trajectories=torch.where(gate[...,None,None,None],conditional['new'],frozen_trajectories)
 probabilities=torch.where(gate[...,None],conditional['probability'],frozen_probabilities)
 return dict(trajectories=trajectories,probabilities=probabilities,conditional_active=gate)
