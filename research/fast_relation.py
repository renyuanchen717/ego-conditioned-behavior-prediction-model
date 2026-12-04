"""Preserve M2I pair batches; vectorize leave-one-vector-out max pooling."""
import os
import torch
import numpy as np
from m2i_live import RelationPredictor

class FastRelation(RelationPredictor):
 def __init__(self,checkpoint,verify=False,skip_unused_raster=False,packed=False,skip_raster_preprocessing=False):
  super().__init__(checkpoint);self.verify=verify;self.skip_unused_raster=skip_unused_raster;self.packed=packed;self.calls=0;self.agreement=[]
  self.skip_raster_preprocessing=skip_raster_preprocessing;self.encoding_agreement=[]
  assert not skip_raster_preprocessing or skip_unused_raster
 @torch.inference_mode()
 def predict(self,ctx,target_ids,api,ego,origin):
  budget=int(os.environ.get('VE_RELATION_TARGETS','0'))
  if not 0<budget<len(target_ids):
   return super().predict(ctx,target_ids,api,ego,origin)
  agent=ctx['data']['agent']
  ordered=ctx['metadata']['ordered_track_ids']; ego_index=ordered.index(ctx['metadata']['ego_track_id'])
  indices=np.array([ordered.index(token) for token in target_ids])
  xy=agent.position[:,10].numpy(); velocity=agent.velocity[:,10].numpy()
  relative=xy[indices]-xy[ego_index]; dv=velocity[indices]-velocity[ego_index]
  t=np.clip(-np.sum(relative*dv,axis=-1)/np.maximum(np.sum(dv*dv,axis=-1),1e-8),0,8)
  distance=np.linalg.norm(relative+dv*t[:,None],axis=-1)
  eligible=(agent.type.numpy()[indices]==1)&agent.observed_history_mask.numpy()[indices].all(axis=1)&agent.current_observed.numpy()[indices]
  keep=np.flatnonzero(eligible)
  keep=np.sort(keep[np.argsort(distance[keep],kind='stable')[:budget]])
  partial=super().predict(ctx,[target_ids[i] for i in keep],api,ego,origin)
  result=dict(track_ids=target_ids)
  for key in ('classes','probability','ego_influencer','unsupported_fallback'):
   values=partial[key]
   fill={'classes':-1,'probability':0,'ego_influencer':False,'unsupported_fallback':True}[key]
   result[key]=np.full((len(target_ids),*values.shape[1:]),fill,dtype=values.dtype)
   result[key][keep]=values
  return result
 def roadgraph(self,api,point,origin):
  if getattr(self,'prepared_roads',None) is not None:return self.prepared_roads
  if not os.environ.get('VE_RELATION_MAP_CACHE'):
   return super().roadgraph(api,point,origin)
  from relation_roadgraph import encode_roads
  if getattr(self,'_map_cache_api',None) is not api:
   self._map_cache_api=api
   self._static_samples={}
  return encode_roads(api,point,origin,self._static_samples)
 def encode(self,trajectory,valid,types,decoded):
  if not self.skip_raster_preprocessing:return super().encode(trajectory,valid,types,decoded)
  import m2i_live as base
  assert trajectory.shape[1:]==(91,7) and not valid[:,11:].any() and not trajectory[:,11:].any()
  a=self.args;original_params=a.other_params
  a.other_params=[x for x in original_params if x!='raster']
  try:
   normalizer=base.utils.Normalizer(float(trajectory[0,10,0]),float(trajectory[0,10,1]),float(-trajectory[0,10,4]+np.pi/2))
   xy=trajectory.copy();xy[:,:,:2]=base.cy.get_normalized(xy[:,:,:2].copy(),normalizer)
   vectors,spans,_=base.cy.get_agents(xy,valid.astype(np.int32),types.astype(np.int32),False,a)
   start=len(spans)
   roads,rspans,_,_=base.cy.get_roads({k:torch.as_tensor(v.copy()) for k,v in decoded.items()},normalizer,a)
   matrix=np.concatenate([vectors,roads]);spans=np.concatenate([spans,rspans+len(vectors)])
   mapping=dict(matrix=matrix,polyline_spans=[slice(int(s),int(e)) for s,e in spans],map_start_polyline_idx=start)
  finally:a.other_params=original_params
  if self.verify and self.calls<20:
   reference=super().encode(trajectory,valid,types,decoded)
   np.testing.assert_array_equal(mapping['matrix'],reference['matrix'])
   assert mapping['polyline_spans']==reference['polyline_spans'] and mapping['map_start_polyline_idx']==reference['map_start_polyline_idx']
   mapping['image']=reference['image'] # Needed only by the diagnostic original encoder.
   self.encoding_agreement.append(dict(matrix_exact=True,spans_exact=True,vectors=len(matrix)))
  return mapping
 @torch.inference_mode()
 def probabilities(self,mappings):
  module=self.model.sub_graph;original=module.forward
  def forward(hidden,lengths=None):
   batch,vectors,width=hidden.shape
   if lengths is None:lengths=[vectors]*batch
   valid=torch.arange(vectors,device=hidden.device)[None,:]<torch.tensor(lengths,device=hidden.device)[:,None]
   for layer in module.layers:
    encoded=layer(hidden)
    masked=encoded.masked_fill(~valid[:,:,None],-10000.)
    if vectors==1:others=torch.zeros_like(encoded)
    else:
     values,indices=masked.topk(2,dim=1)
     same=indices[:,0,None,:]==torch.arange(vectors,device=hidden.device)[None,:,None]
     others=torch.where(same,values[:,1,None,:],values[:,0,None,:]).clamp_min(0)
    hidden=torch.cat([encoded,others],dim=-1)
   # Preserve upstream final pooling, including its padded-vector behavior.
   return hidden.max(dim=1).values
  original_encoder=self.model.forward_encode_sub_graph
  def packed_encoder(mapping,matrices,spans,device,batch_size):
   # Preserve the original pair-batch padding width and polyline order.
   pieces=[matrix[span] for matrix,scene_spans in zip(matrices,spans) for span in scene_spans]
   lengths=[len(x) for x in pieces]
   padded=np.zeros((len(pieces),max(lengths),pieces[0].shape[-1]),np.float32)
   for i,x in enumerate(pieces):padded[i,:len(x)]=x
   encoded=module(torch.as_tensor(padded,device=device),lengths)
   elements=[];offset=0
   for scene_spans,item in zip(spans,mapping):
    features=encoded[offset:offset+len(scene_spans)];offset+=len(scene_spans)
    split=item['map_start_polyline_idx'];agents=features[:split];lanes=features[split:]
    assert 'laneGCN-4' in self.args.other_params and self.args.infMLP==0
    lanes=lanes+self.model.laneGCN_A2L(lanes.unsqueeze(0),torch.cat([lanes,agents[:1]]).unsqueeze(0)).squeeze(0)
    elements.append(torch.cat([agents,lanes]))
   return elements,None
  module.forward=forward
  if self.packed:
   assert self.skip_unused_raster
   self.model.forward_encode_sub_graph=packed_encoder
  original_params=self.args.other_params
  if self.skip_unused_raster:self.args.other_params=[x for x in original_params if x!='raster']
  try:prob=super().probabilities(mappings)
  finally:
   module.forward=original
   self.model.forward_encode_sub_graph=original_encoder
   self.args.other_params=original_params
  if self.verify and self.calls<20:
   reference=super().probabilities(mappings)
   error=float(abs(prob-reference).max())
   self.agreement.append(dict(batch=self.calls,pairs=len(mappings),max_probability_error=error,same_classes=bool(np.array_equal(prob.argmax(-1),reference.argmax(-1)))))
   np.testing.assert_allclose(prob,reference,rtol=2e-5,atol=2e-5)
   assert np.array_equal(prob.argmax(-1),reference.argmax(-1))
  self.calls+=1
  return prob
