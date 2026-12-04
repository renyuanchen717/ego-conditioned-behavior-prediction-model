"""Assemble native M2I road features from static samples and a fresh local query."""
import numpy as np
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer


def sample_object(obj, layer):
    if layer == Layer.CROSSWALK:
        xy = np.asarray(obj.polygon.exterior.coords)[:, :2]
    else:
        xy = np.array([[p.x, p.y] for p in obj.baseline_path.discrete_path])
    if len(xy) < 2:
        return None
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=-1))]
    keep = np.r_[True, np.diff(distance) > 1e-6]
    distance, xy = distance[keep], xy[keep]
    if len(xy) < 2:
        return None
    query = np.arange(0, distance[-1] + .01, 1.)
    if len(query) < 2:
        return None
    return np.stack([np.interp(query, distance, xy[:, k]) for k in range(2)], -1)


def encode_roads(api, point, origin, cache):
    layers = [Layer.LANE, Layer.LANE_CONNECTOR, Layer.CROSSWALK]
    from live_map_query import nearby
    objects = nearby(api,point, 120, layers)
    signature=tuple((layer,obj.id) for layer in layers for obj in sorted(objects[layer],key=lambda x:str(x.id)))
    last=cache.get('packed_roads')
    if last is None or last[0]!=signature:
        features=[]
        for key in signature:
            if key not in cache:
                cache[key]=sample_object(api.get_map_object(key[1],key[0]),key[0])
            if cache[key] is not None:
                features.append((cache[key],18 if key[0]==Layer.CROSSWALK else 2))
        assert len(features)<1000
        lengths=np.array([len(xy) for xy,_ in features],dtype=int)
        assert (lengths<2500).all()
        absolute=np.concatenate([xy for xy,_ in features]) if features else np.empty((0,2))
        ids=np.repeat(np.arange(len(features),dtype=np.int32),lengths)
        types=np.repeat(np.array([typ for _,typ in features],dtype=np.int32),lengths)
        index=np.arange(len(ids))
        left=np.maximum(index-1,0)
        right=np.minimum(index+1,len(ids)-1)
        starts=lengths.cumsum()-lengths
        ends=starts+lengths-1
        left[starts]=starts
        right[ends]=ends
        scale=(1./(right-left))[:,None]
        last=signature,absolute,ids,types,left,right,scale
        cache['packed_roads']=last
    _,absolute,ids,types,left,right,scale=last
    local=absolute-origin
    total=len(ids)
    delta=(local[right]-local[left])*scale
    delta/=np.linalg.norm(delta,axis=-1,keepdims=True).clip(1e-6)
    xyz=np.zeros((total,3),np.float32)
    direction=np.zeros_like(xyz)
    xyz[:,:2]=local
    direction[:,:2]=delta
    data = {f'roadgraph_samples/{k}': v for k,v in (
        ('xyz',xyz),('dir',direction),('type',types),('id',ids),('valid',np.ones(total,np.int32)))}
    for key in ['x','y','state','valid','id']:
        data['traffic_light_state/current/'+key] = np.zeros(0,np.float32 if key in ['x','y'] else np.int32)
    return data
