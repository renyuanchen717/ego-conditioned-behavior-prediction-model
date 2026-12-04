import ctypes
import os
import numpy as np

lib=ctypes.CDLL(os.environ['VE_PATH_LIBRARY'])
buffer=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.interpolate_se2.argtypes=[buffer,buffer,ctypes.c_size_t,buffer,ctypes.c_size_t,buffer]
lib.interpolate_se2.restype=None

def interpolate(station,pose,distances):
    query=np.asarray(distances,dtype=np.float64,order='C')
    result=np.empty(query.shape+(3,))
    lib.interpolate_se2(station,pose,len(station),query,query.size,result)
    return result
