import ctypes
import os
import numpy as np
import shapely
from functools import lru_cache

@lru_cache(maxsize=1)
def _kernel():
    f=ctypes.CDLL(os.environ['VE_TTC_BROADPHASE']).possible
    f.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*4+[ctypes.c_void_p]
    f.restype=None
    return f

def potential(corners, observation):
    coords=np.ascontiguousarray(corners,dtype=np.float64)
    maps=observation._occupancy_maps
    cached=getattr(observation,'_batch_bounds',None)
    if cached is None or cached[0] is not maps:
        boxes=np.ascontiguousarray([shapely.bounds(m._geometries) for m in maps],dtype=np.float64)
        observation._batch_bounds=(maps,boxes)
    else:
        boxes=cached[1]
    n,t,k,p,d=coords.shape
    res=observation._observation_sample_res
    assert (k,p,d)==(4,5,2) and (t+8)//res<len(maps)
    mask=np.empty((n,t,k),dtype=np.uint8)
    _kernel()(coords.ctypes.data,boxes.ctypes.data,n,t,boxes.shape[1],res,mask.ctypes.data)
    return mask.view(np.bool_)
