"""Official M2I history-only v2v relation network, adapted to live nuPlan observations.
No WOMD saved relation labels, future trajectories or geometry classifier are used.
"""
import sys,argparse,json,hashlib,os
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ['M2I_ROOT'])/'src'
sys.path[:0]=[str(ROOT/'m2i_vendor'),str(SOURCE)]
import m2i_utils as utils
import utils_cython as cy
from m2i_modeling.vectornet import VectorNet

class RelationPredictor:
 def __init__(self,checkpoint,device='cuda'):
  parser=argparse.ArgumentParser();utils.add_argument(parser);a=parser.parse_args([])
  a.hidden_size=128;a.future_frame_num=80;a.mode_num=6;a.infMLP=0;a.agent_type='vehicle';a.do_eval=True;a.do_train=False;a.waymo=True;a.nuscenes=False;a.classify_sub_goals=False;a.visualize=False
  a.other_params=['train_relation','pair_vv','pred_with_threshold','l1_loss','densetnt','goals_2D','enhance_global_graph','laneGCN','point_sub_graph','laneGCN-4','stride_10_2','raster']
  a.log_dir=str(Path(os.environ['RAD_OUTPUT'])/'m2i_logs');Path(a.log_dir).mkdir(exist_ok=True);a.relation_pred_threshold=.9;a.vehicle_r_pred_threshold=None;utils.args=a
  self.args=a;self.device=device;self.model=VectorNet(a).to(device).eval().requires_grad_(False)
  state=torch.load(checkpoint,map_location='cpu',weights_only=False)
  if 'state_dict' in state:state=state['state_dict']
  self.model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
  self.checkpoint_hash=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
 def encode(self,trajectory,valid,types,decoded):
  assert trajectory.shape[1:]==(91,7) and not valid[:,11:].any() and not trajectory[:,11:].any()
  a=self.args;a.image=np.zeros((224,224,60),np.int8)
  normalizer=utils.Normalizer(float(trajectory[0,10,0]),float(trajectory[0,10,1]),float(-trajectory[0,10,4]+np.pi/2))
  xy=trajectory.copy();xy[:,:,:2]=cy.get_normalized(xy[:,:,:2].copy(),normalizer)
  vectors,spans,_=cy.get_agents(xy,valid.astype(np.int32),types.astype(np.int32),False,a)
  start=len(spans)
  roads,rspans,_,_=cy.get_roads({k:torch.as_tensor(v.copy()) for k,v in decoded.items()},normalizer,a)
  matrix=np.concatenate([vectors,roads]);spans=np.concatenate([spans,rspans+len(vectors)])
  return dict(matrix=matrix,polyline_spans=[slice(int(s),int(e)) for s,e in spans],map_start_polyline_idx=start,image=a.image.copy())
 @torch.inference_mode()
 def probabilities(self,mappings):
  # Same encoder/global graph/relation decoder as the official forward; skip GT-based loss and logging only.
  m=self.model;n=len(mappings)
  elements,_=m.forward_encode_sub_graph(mappings,[x['matrix'] for x in mappings],[x['polyline_spans'] for x in mappings],self.device,n)
  inputs,lengths=utils.merge_tensors(elements,device=self.device);maximum=max(lengths)
  mask=torch.zeros(n,maximum,maximum,device=self.device)
  for i,length in enumerate(lengths):mask[i,:length,:length]=1
  hidden=m.global_graph(inputs,mask,mappings)
  logits=m.decoder.relation_decoder(hidden[:,:2].reshape(n,-1))
  return logits.softmax(-1).cpu().numpy()
 def roadgraph(self,api,point,origin):
  from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
  objects=api.get_proximal_map_objects(point,120,[L.LANE,L.LANE_CONNECTOR,L.CROSSWALK]);features=[]
  for layer in [L.LANE,L.LANE_CONNECTOR,L.CROSSWALK]:
   for o in sorted(objects[layer],key=lambda x:str(x.id)):
    if layer==L.CROSSWALK:xy=np.asarray(o.polygon.exterior.coords)[:,:2];typ=18
    else:xy=np.array([[p.x,p.y] for p in o.baseline_path.discrete_path]);typ=2
    if len(xy)<2:continue
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=-1))];keep=np.r_[True,np.diff(dist)>1e-6];dist=dist[keep];xy=xy[keep]
    if len(xy)<2:continue
    query=np.arange(0,dist[-1]+.01,1.);res=np.stack([np.interp(query,dist,xy[:,k]) for k in range(2)],-1)-origin
    if len(res)>1:features.append((res,typ))
  assert len(features)<1000,'M2I map feature capacity exceeded'
  xyz=[];directions=[];types=[];ids=[]
  for i,(xy,typ) in enumerate(features):
   assert len(xy)<2500
   delta=np.gradient(xy,axis=0);delta/=np.linalg.norm(delta,axis=-1,keepdims=True).clip(1e-6)
   xyz.extend(np.c_[xy,np.zeros(len(xy))]);directions.extend(np.c_[delta,np.zeros(len(xy))]);types.extend([typ]*len(xy));ids.extend([i]*len(xy))
  d={'roadgraph_samples/xyz':np.asarray(xyz,np.float32).reshape(-1,3),'roadgraph_samples/dir':np.asarray(directions,np.float32).reshape(-1,3),'roadgraph_samples/type':np.array(types,np.int32),'roadgraph_samples/id':np.array(ids,np.int32),'roadgraph_samples/valid':np.ones(len(ids),np.int32)}
  # Official relation.yaml has no tf_poly/tf_raster. Unavailable light fields remain explicitly invalid.
  for key in ['x','y','state','valid','id']:d['traffic_light_state/current/'+key]=np.zeros(0,np.float32 if key in ['x','y'] else np.int32)
  return d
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
  for start in range(0,len(mappings),2):
   p=self.probabilities(mappings[start:start+2])
   for (k,egopos),prob in zip(where[start:start+2],p):
    # Preserve official relation forward: pred_with_threshold alone does not apply threshold when vehicle_r_pred_threshold=None.
    label=int(prob.argmax());classes[k]=label;probs[k]=prob;gate[k]=label==egopos
  return dict(classes=classes,probability=probs,ego_influencer=gate,track_ids=target_ids,unsupported_fallback=classes<0)
