"""Prepare frozen WOMD backbone features, ERD-6 targets, and evaluation routing."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData
from calibrate import ROOT, Scenario
from waymo_features import WaymoDataset
from ndp_adapter.frozen_backbone import FrozenBackbone
from ego_inputs import build_inputs

OUT=ROOT.parents[3]/'WOMD_interaction'
CACHE=OUT/'features'
CFG=Path(os.environ['ECP_ROOT'])
FORMAT=1


def cache_path(scene):
    return CACHE/scene[:2]/(scene+'.pt')


@lru_cache(None)
def converter():
    return WaymoDataset('', 'train', dim=2)


def read_graph(row):
    with (ROOT/row['shard']).open('rb') as stream:
        stream.seek(row['offset'])
        s=Scenario.FromString(stream.read(row['length']))
    assert s.scenario_id==row['scene']
    start=row['anchor']-10
    if start or len(s.timestamps_seconds)!=91:
        for seq in [s.timestamps_seconds,s.dynamic_map_states]+[t.states for t in s.tracks]:
            del seq[start+91:]
            del seq[:start]
        s.current_time_index=10
    ids=[t.id for t in s.tracks if any(x.valid for x in t.states[:11])]
    current=[t.id for t in s.tracks if t.states[10].valid]
    usable={r[0] for r in row['reactors']}.intersection(current)
    if not usable or not all(x.valid for x in s.tracks[s.sdc_track_index].states):
        return dict(reason='no_current_reactor' if not usable else 'incomplete_ego_plan')
    # The two WOMD challenge target lists do not define our custom queries.
    del s.tracks_to_predict[:]
    del s.objects_of_interest[:]
    conv=converter()
    ag=conv.get_agent_features(s)
    assert list(ag['id'].numpy())==ids
    hv=torch.tensor([[p.valid for p in t.states[:11]] for t in s.tracks if t.id in ids])
    ag['observed_history_mask']=hv
    ag['current_observed']=hv[:,-1]
    data=HeteroData({'agent':ag,**conv.get_map_features(s)})
    for key in ('agent','map_polygon','map_point'):
        data[key].ptr=torch.tensor([0,data[key].num_nodes])
    meta=dict(ordered_track_ids=ids,ego_track_id=row['ego'])
    return dict(data=data,metadata=meta,raw=s.SerializeToString() if row.get('route',False) else None)


def roadgraph(s):
    xyz=[]; directions=[]; ids=[]; types=[]
    for f in s.map_features:
        kind=f.WhichOneof('feature_data')
        feature=getattr(f,kind)
        if kind in ('lane','road_line','road_edge'):
            points=feature.polyline
            typ=feature.type+{'lane':0,'road_line':5,'road_edge':14}[kind]
        elif kind=='stop_sign':
            points=[feature.position];typ=17
        elif kind in ('crosswalk','speed_bump'):
            points=feature.polygon;typ={'crosswalk':18,'speed_bump':19,'driveway':20}[kind]
        else:continue
        arr=np.array([[p.x,p.y,p.z] for p in points],np.float32).reshape(-1,3)
        if not len(arr):continue
        direction=np.diff(arr,axis=0,prepend=arr[:1])
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
        xyz.append(arr);directions.append(direction)
        ids.extend([len(xyz)-1]*len(arr));types.extend([typ]*len(arr))
    decoded={'roadgraph_samples/'+k:v for k,v in dict(xyz=np.concatenate(xyz),dir=np.concatenate(directions),
                id=np.asarray(ids,np.int32),type=np.asarray(types,np.int32),valid=np.ones(len(ids),np.int32)).items()}
    for key in ['x','y','state','valid','id']:
        decoded['traffic_light_state/current/'+key]=np.zeros(0,np.float32 if key in ('x','y') else np.int32)
    return decoded


def get_gate(router,s,ag,ids,ego,targets):
    ei=ids.index(ego)
    current=ag.current_observed.numpy()
    vm=np.zeros((len(ids),91),np.int32)
    vm[:,:11]=ag.observed_history_mask.numpy()
    tg=np.zeros((len(ids),91,7),np.float32)
    tg[:,:11]=torch.cat([ag.position[:,:11,:2],ag.length[:,:,None],ag.width[:,:,None],
                         ag.heading[:,:11,None],ag.velocity[:,:11,:2]],-1).numpy()
    typ=ag.type.numpy().astype(np.int32)
    roads=roadgraph(s)
    result=set()
    for u in targets:
        j=ids.index(u)
        if typ[j]!=1 or not vm[j,:11].all():continue
        pair=sorted((ei,j),key=lambda i:ids[i])
        order=pair+[i for i in range(len(ids)) if current[i] and i not in pair]
        # Upstream Cython uses fixed-size per-polyline buffers: remap only
        # visible features (its normalized visibility radius is 80m at y=30).
        near=((roads['roadgraph_samples/xyz'][:,:2]-tg[pair[0],10,:2])**2).sum(1)<=111**2
        local={k:(v[near].copy() if k.startswith('roadgraph') else v) for k,v in roads.items()}
        _,index=np.unique(local['roadgraph_samples/id'],return_inverse=True)
        local['roadgraph_samples/id']=index.astype(np.int32)
        if index.size and (index.max()>=1000 or np.bincount(index).max()>=2500):
            raise ValueError('roadgraph exceeds official relation capacity')
        m=router.encode(tg[order].copy(),vm[order],typ[order],local)
        label=router.probabilities([m])[0].argmax()
        if label==pair.index(ei):result.add(u)
    return result


@torch.no_grad()
def feature(row,ctx,model,router=None):
    if 'reason' in ctx:return ctx
    ag=ctx['data']['agent']
    ids=ctx['metadata']['ordered_track_ids']
    target_ids={r[0] for r in row['reactors']}
    plan=ag.position[ag.av_index,11:,:2].clone()
    position=ag.position.clone()
    heading=ag.heading.clone()
    velocity=ag.velocity.clone()
    valid=ag.valid_mask[:,11:].clone()
    ag.position[:,11:]=0
    ag.velocity[:,11:]=0
    ag.heading[:,11:]=0
    ag.valid_mask[:,11:]=False
    ag.predict_mask[:,11:]=ag.current_observed[:,None]
    data=ctx['data'].clone().to('cuda')
    enc,pred=model.forward_history_only(data)
    ix=ag.current_observed.nonzero().flatten()
    targets=ix[ix!=ag.av_index]
    def cpu(x):return x.detach().cpu()
    f=dict(Ea=cpu(enc['x_a'][ix,-1]),Em=cpu(enc['x_pl'][:,-1]),mu=cpu(pred['mu'][targets]),
           log_w=cpu(pred['log_w'][targets]),origin=ag.position[targets,10,:2],yaw=ag.heading[targets,10],
           metadata=dict(context_ids=[ids[i] for i in ix],track_ids=[ids[i] for i in targets],ego_track_id=row['ego']))
    x,kept=build_inputs(f,ctx,plan)
    selected=[ids.index(u) for u in kept]
    dy=position[selected,11:,:2]-x['origin'][:,None]
    yaw=x['yaw']
    co,si=yaw.cos(),yaw.sin()
    rot=torch.stack([co,-si,si,co],-1).reshape(-1,2,2)
    heading=heading[selected,11:]-yaw[:,None]
    mask=torch.tensor([u in target_ids for u in kept])
    x.update(gt=dy@rot,gt_heading=torch.atan2(heading.sin(),heading.cos()),gt_abs_velocity=velocity[selected,:,:2],
             native_current_velocity=velocity[selected,10,:2],future_valid=valid[selected],reactor_mask=mask)
    if router is not None:
        gate=get_gate(router,Scenario.FromString(ctx['raw']),ag,ids,row['ego'],target_ids.intersection(kept))
        x['learned_gate']=torch.tensor([u in gate for u in kept])
    x.update(scene_id=row['scene'],agent_ids=kept)
    return x
