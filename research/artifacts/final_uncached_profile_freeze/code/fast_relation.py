"""Preserve M2I pair batches; vectorize leave-one-vector-out max pooling."""
import torch
import numpy as np
from m2i_live import RelationPredictor

class FastRelation(RelationPredictor):
 def __init__(self,checkpoint,verify=False,skip_unused_raster=False,packed=False):
  super().__init__(checkpoint);self.verify=verify;self.skip_unused_raster=skip_unused_raster;self.packed=packed;self.calls=0;self.agreement=[]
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
