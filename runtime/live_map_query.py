"""Query static nuPlan geometry in original row order using one STRtree per map layer."""
from functools import lru_cache
import numpy as np
import shapely
from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap


@lru_cache(maxsize=16)
def _index(api,layer):
    frame=api._get_vector_map_layer(layer)
    return shapely.STRtree(frame.geometry.to_numpy()),frame['fid'].to_numpy()


@lru_cache(maxsize=64)
def _near(api,x,y,radius,layer):
    tree,ids=_index(api,layer)
    box=shapely.box(x-radius,y-radius,x+radius,y+radius)
    rows=np.sort(tree.query(box,predicate='intersects'))
    return tuple(api.get_map_object(ids[i],layer) for i in rows)


def nearby(api,point,radius,layers):
    if type(api) is not NuPlanMap:
        return api.get_proximal_map_objects(point,radius,layers)
    return {layer:_near(api,point.x,point.y,radius,layer) for layer in layers}
