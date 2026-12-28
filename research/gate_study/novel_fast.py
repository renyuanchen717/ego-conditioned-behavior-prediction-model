"""Optional GH200 inference-only selector. Compile novel_select.cu first."""
import ctypes as ct
import torch
from novel import dest,expand

run=ct.CDLL(str(dest/'selector.so')).run_select
run.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_float,ct.c_void_p]
run.restype=ct.c_int

@torch.inference_mode()
def fast(y,p,ctrl,score,mat,limit=1.5):
    n=len(y)
    if n==0:return y
    base=y.contiguous()
    extra=expand(ctrl,mat).contiguous()
    out=torch.empty_like(base)
    arr=(base,extra,p,score,out)
    assert all(x.is_cuda and x.device==y.device and x.dtype==torch.float32 for x in arr)
    assert base.shape==(n,6,80,2) and extra.shape==(n,4,80,2)
    assert p.is_contiguous() and p.shape==(n,6) and score.shape==(n,4) and score.stride(1)==1
    with torch.cuda.device(y.device):
        status=run(*(x.data_ptr() for x in arr),n,score.stride(0),limit,torch.cuda.current_stream().cuda_stream)
    if status:raise RuntimeError(status)
    return out
