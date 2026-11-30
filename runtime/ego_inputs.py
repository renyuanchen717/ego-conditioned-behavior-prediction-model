import torch
from interaction_k12.model import INPUT_KEYS

def build_inputs(f,ctx,plan):
 ag=ctx['data']['agent'];ids=ctx['metadata']['ordered_track_ids'];ego=ctx['metadata']['ego_track_id'];ei=ids.index(ego)
 assert int(ag.av_index)==ei and not ag.position[:,11:].any() and not ag.valid_mask[:,11:].any()
 assert f['metadata']['ego_track_id']==ego
 pos=ag.position[:,10,:2];selected=[i for i in range(len(ids)) if ag.current_observed[i]]
 selected.sort(key=lambda i:(float((pos[i]-pos[ei]).square().sum()),ids[i]))
 kept=[ids[i] for i in selected];a=len(kept);ci={u:i for i,u in enumerate(f['metadata']['context_ids'])};ti={u:i for i,u in enumerate(f['metadata']['track_ids'])}
 assert set(ti)<=set(kept)
 native=torch.zeros(a,6,80,2);prob=torch.zeros(a,6);target=torch.tensor([u in ti for u in kept])
 origin=pos[selected].clone();yaw=ag.heading[selected,10].clone()
 for j,u in enumerate(kept):
  if u in ti:
   k=ti[u];torch.testing.assert_close(origin[j],f['origin'][k]);torch.testing.assert_close(yaw[j],f['yaw'][k]);native[j]=f['mu'][k];prob[j]=f['log_w'][k].exp()
 hist=ag.observed_history_mask[selected].clone();poly=ctx['data']['map_polygon'];mpos=poly.position[:,:2]
 ii=sorted(range(len(mpos)),key=lambda i:(float((mpos[i]-pos[ei]).square().sum()),i))[:256]
 nearest=(origin[:,None]-mpos[None]).norm(dim=-1).argmin(-1) if len(mpos) else torch.full((a,),-1)
 x=dict(native=native,native_prob=prob,native_valid=target.clone(),agent_features=torch.stack([f['Ea'][ci[u]] for u in kept]),types=ag.type[selected].long(),origin=origin,yaw=yaw,velocity=ag.velocity[selected,10,:2].clone(),history_mask=hist,ego_role=torch.tensor([u==ego for u in kept]),agent_present_mask=torch.ones(a,dtype=torch.bool),context_mask=torch.ones(a,dtype=torch.bool),target_mask=target,map_features=f['Em'][ii].clone(),map_position=mpos[ii].clone(),map_yaw=poly.orientation[ii].clone(),map_mask=torch.ones(len(ii),dtype=torch.bool),nearest_map=nearest,ego_plan=plan[:,:2].clone(),ego_plan_valid_mask=torch.ones(80,dtype=torch.bool),ego_current=pos[ei].clone())
 if not len(ii):
  for key,tail in [('map_features',(128,)),('map_position',(2,)),('map_yaw',()),('map_mask',())]:x[key]=x[key].new_zeros((1,*tail))
 assert set(x)==set(INPUT_KEYS)
 return x,kept
