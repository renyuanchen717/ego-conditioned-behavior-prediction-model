import ctypes
import os
import numpy as np

_library = ctypes.CDLL(os.environ['VE_LATERAL_LIBRARY'])
_buffer = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_library.lateral_recurrence.argtypes = [_buffer] * 5 + [ctypes.c_size_t] * 2 + [ctypes.c_double] * 2
_library.lateral_recurrence.restype = None

def recurrence(velocity, curvature, dt, wheelbase):
    n, h = velocity.shape
    assert curvature.shape == (n, h)
    matrix = np.empty((n, 3, 3))
    control = np.empty((n, 3, 1))
    bias = np.empty((n, 3))
    _library.lateral_recurrence(np.ascontiguousarray(velocity), np.ascontiguousarray(curvature),
                                matrix, control, bias, n, h, dt, wheelbase)
    return matrix, control, bias
