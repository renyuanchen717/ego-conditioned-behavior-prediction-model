import ctypes
import os
from pathlib import Path
import numpy as np

_library = ctypes.CDLL(os.environ['VE_GRAM_LIBRARY'])
_array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags='C_CONTIGUOUS')
_library.profile_gram.argtypes = [_array, _array] + [ctypes.c_size_t] * 4
_library.profile_gram.restype = None

def gram(design):
    batch, rows, cols = design.shape
    assert rows in (cols, 2 * cols)
    result = np.empty((batch, cols, cols), dtype=np.float64)
    _library.profile_gram(design, result, batch, rows, cols, rows // cols)
    return result
