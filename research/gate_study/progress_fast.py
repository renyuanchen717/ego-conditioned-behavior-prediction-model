"""Batched auxiliary output, using plan-major row order."""
import ctypes as ct
import torch
from progress_head import out,trained,reference,path_features,project,expand,shape,basis

def kernel():
    fn=ct.CDLL(str(out/'pick.so')).run_pick
    fn.argtypes=[ct.c_void_p]*7+[ct.c_int]*2+[ct.c_void_p]
    fn.restype=ct.c_int
    return fn

def fused(fn,y,lanes,arc,l,mat):
    rows=len(y)
    a=len(lanes)
    assert a and rows and rows%a==0
    assert y.shape==(rows,6,80,2) and lanes.shape==(a,6,81,2)
    assert arc.shape==(rows,6,3,8) and l.shape==(rows,6,3) and mat.shape==(8,80)
    traj=y.new_empty(rows,80,2)
    idx=torch.empty(rows,device=y.device,dtype=torch.int32)
    args=[y,lanes,arc,l,mat]
    assert y.is_cuda and all(t.device==y.device and t.is_contiguous() and t.dtype==torch.float32 for t in args)
    with torch.cuda.device(y.device):
        status=fn(*(t.data_ptr() for t in args+[traj,idx]),rows,a,torch.cuda.current_stream().cuda_stream)
    if status:raise RuntimeError(status)
    return traj,idx

def eager(y,lanes,arc,l,mat):
    bank=lanes.repeat(len(y)//len(lanes),1,1,1)
    extra=expand(project(bank,arc),mat)
    novel=(shape(extra)[:,:,None]!=shape(y)[:,None]).all(2)
    val,idx=l.flatten(1).masked_fill(~novel,-torch.inf).max(1)
    chosen=extra[torch.arange(len(y),device=y.device),idx]
    return chosen.masked_fill(~val.isfinite()[:,None,None],0),idx.int().masked_fill(~val.isfinite(),-1)

class Auxiliary:
    def __init__(self):
        self.net=trained()
        self.mat=basis()
        self.fn=kernel()
    def prepare(self,x,lanes,length,speed):
        self.lanes=lanes
        self.length=length
        self.c=self.net.cache(path_features(lanes,length,speed),x['agent_features'])
        self.v=reference(x['native'],x['native_prob'])
    def __call__(self,y,f,fast=True):
        def repeat(t):
            return t[None].expand(len(y)//len(t),*t.shape).flatten(0,1)
        arc,l=self.net(repeat(self.c),f,repeat(self.v))
        ok=(arc[...,7]<=repeat(self.length)[...,None])&(arc[...,7]>5)
        args=y,self.lanes,arc,l.masked_fill(~ok,-torch.inf),self.mat
        return fused(self.fn,*args) if fast else eager(*args)



class SharedAuxiliary:
    """Only novelty filtering depends on the plan through its six predictions."""
    def __init__(self):
        self.net=trained(blind=True)
        self.mat=basis()
    def prepare(self,x,lanes,length,speed,f):
        c=self.net.cache(path_features(lanes,length,speed),x['agent_features'])
        v=reference(x['native'],x['native_prob'])
        arc,l=self.net(c,torch.nn.functional.pad(f[:,:,:22],(0,32)),v)
        ok=(arc[...,7]<=length[...,None])&(arc[...,7]>5)
        self.score=l.masked_fill(~ok,-torch.inf).flatten(1)
        self.z=expand(project(lanes,arc),self.mat)
        self.labels=shape(self.z)
    def __call__(self,y):
        a=len(self.z)
        labels=shape(y).view(-1,a,6)
        novel=(labels[:,:,None]!=self.labels[None,:,:,None]).all(3)
        val,ix=self.score[None].masked_fill(~novel,-torch.inf).max(2)
        q=self.z[torch.arange(a,device=y.device),ix]
        return q.masked_fill(~val.isfinite()[:,:,None,None],0).flatten(0,1),ix.int().masked_fill(~val.isfinite(),-1).flatten()
