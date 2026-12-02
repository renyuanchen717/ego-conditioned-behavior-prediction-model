"""Larger history-only M2I batches, checked against original pair batching."""
import numpy as np
import torch
from m2i_live import RelationPredictor
class BatchedRelation(RelationPredictor):
 def __init__(self,checkpoint,batch_size=8,verify=False):
  super().__init__(checkpoint)
  self.batch_size=batch_size;self.verify=verify;self.calls=0;self.agreement=[]
 @torch.inference_mode()
 def predict(self,ctx,target_ids,api,ego,origin):
  ag=ctx['data']['agent'];ids=ctx['metadata']['ordered_track_ids'];ei=ids.index(ctx['metadata']['ego_track_id'])
  assert not ag.position[:,11:].any() and not ag.valid_mask[:,11:].any()
  # Deterministic surrogate numeric IDs ordered by persistent track token; both pair orders are explicitly mapped.
  stable={u:i for i,u in enumerate(sorted(ids))};current=ag.current_observed.numpy();hv=ag.observed_history_mask.numpy()
  tg=np.zeros((len(ids),91,7),np.float32);tg[:,:11,:2]=ag.position[:,:11].numpy();tg[:,:11,2]=ag.length.numpy();tg[:,:11,3]=ag.width.numpy();tg[:,:11,4]=ag.heading[:,:11].numpy();tg[:,:11,5:7]=ag.velocity[:,:11].numpy()
  vm=np.zeros((len(ids),91),np.int32);vm[:,:11]=hv
  types=ag.type.numpy().astype(np.int32);decoded=self.roadgraph(api,ego.center.point,origin)
  mappings=[];where=[];classes=np.full(len(target_ids),-1,np.int32);probs=np.zeros((len(target_ids),3),np.float32);gate=np.zeros(len(target_ids),bool)
  for k,u in enumerate(target_ids):
   j=ids.index(u)
   if types[j]!=1 or not current[j] or not hv[j].all():continue
   pair=sorted([ei,j],key=lambda i:stable[ids[i]])
   order=pair+[i for i in range(len(ids)) if current[i] and i not in pair]
   mappings.append(self.encode(tg[order].copy(),vm[order],types[order],decoded));where.append((k,pair.index(ei)))
  for start in range(0,len(mappings),self.batch_size):
   p=self.probabilities(mappings[start:start+self.batch_size])
   if self.verify and self.calls<5:
    reference=np.concatenate([self.probabilities(mappings[j:min(j+2,start+self.batch_size)]) for j in range(start,min(start+self.batch_size,len(mappings)),2)])
    np.testing.assert_allclose(p,reference,rtol=2e-5,atol=2e-5)
    assert np.array_equal(p.argmax(-1),reference.argmax(-1))
    self.agreement.append(dict(call=self.calls,pairs=len(p),max_probability_error=float(abs(p-reference).max())))
   for (k,egopos),prob in zip(where[start:start+self.batch_size],p):
    # Preserve official relation forward: pred_with_threshold alone does not apply threshold when vehicle_r_pred_threshold=None.
    label=int(prob.argmax());classes[k]=label;probs[k]=prob;gate[k]=label==egopos
  self.calls+=1
  return dict(classes=classes,probability=probs,ego_influencer=gate,track_ids=target_ids,unsupported_fallback=classes<0)
