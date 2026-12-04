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
    features = []
    for layer in layers:
        for obj in sorted(objects[layer], key=lambda x: str(x.id)):
            key = layer, obj.id
            if key not in cache:
                cache[key] = sample_object(obj, layer)
            if cache[key] is not None:
                features.append((cache[key] - origin, 18 if layer == Layer.CROSSWALK else 2))
    assert len(features) < 1000
    total = sum(len(xy) for xy,_ in features)
    xyz = np.zeros((total, 3), np.float32)
    direction = np.zeros_like(xyz)
    types = np.empty(total, np.int32)
    ids = np.empty_like(types)
    start = 0
    for i, (xy, typ) in enumerate(features):
        assert len(xy) < 2500
        rows = slice(start, start + len(xy))
        delta = np.gradient(xy, axis=0)
        delta /= np.linalg.norm(delta, axis=-1, keepdims=True).clip(1e-6)
        xyz[rows,:2], direction[rows,:2] = xy, delta
        types[rows], ids[rows] = typ, i
        start = rows.stop
    data = {f'roadgraph_samples/{k}': v for k,v in (
        ('xyz',xyz),('dir',direction),('type',types),('id',ids),('valid',np.ones(total,np.int32)))}
    for key in ['x','y','state','valid','id']:
        data['traffic_light_state/current/'+key] = np.zeros(0,np.float32 if key in ['x','y'] else np.int32)
    return data
