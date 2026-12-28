"""GH200: shared features, six output trajectories, no GT inputs."""
import ctypes as ct
import torch
from interaction_k12.frames import to_local
from joint import trained,dest,basis,expand

def lib(name,fn,types):
    run=getattr(ct.CDLL(str(dest/(name+'.so'))),fn)
    run.argtypes=types+[ct.c_void_p]
    run.restype=ct.c_int
    return run

features=lib('features','run_features',[ct.c_void_p]*4+[ct.c_int]*2)
insert=lib('selector7','run_select',[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_float])

def launch(fn,arrays,*args):
    device=arrays[0].device
    assert all(x.device==device and x.is_cuda and x.dtype==torch.float32 and x.is_contiguous() for x in arrays)
    with torch.cuda.device(device):
        status=fn(*(x.data_ptr() for x in arrays),*args,torch.cuda.current_stream().cuda_stream)
    if status:raise RuntimeError(status)

def shared(x,current,plans):
    a=len(x['native'])
    p=len(plans)
    origin,yaw,t=x['origin'],x['yaw'],x['types']
    knots=x['native'][:, :,9::10].contiguous()
    ego=to_local(current,origin,yaw)
    types=torch.stack([t==k for k in (1,2,3)],-1)
    fixed=torch.cat((x['native_prob'].clamp_min(1e-8).log().unsqueeze(-1),knots.flatten(2)/30,
                     (ego/30)[:,None].expand(-1,6,-1),types[:,None].expand(-1,6,-1)),2)
    local=to_local(plans[:,None,9::10,:2],origin[None,:,None],yaw[None,:,None]).contiguous()
    assert knots.shape==(a,6,8,2) and fixed.shape==(a,6,22) and local.shape==(p,a,8,2)
    f=plans.new_empty(p*a,6,54)
    if p*a:launch(features,[fixed,knots,local,f],a,p*a*6)
    return f

def select(y,p,ctrl,scores,mat,limit):
    n=len(y)
    if not n:return y
    z=expand(ctrl,mat).contiguous()
    result=torch.empty_like(y,memory_format=torch.contiguous_format)
    assert y.shape==(n,6,80,2) and z.shape==(n,7,80,2) and p.shape==(n,6) and scores.shape==(n,7)
    launch(insert,[y.contiguous(),z,p,scores.contiguous(),result],n,7,limit)
    return result

class Predictor:
    def __init__(self,limit,cut):
        self.net=trained('joint')
        self.motion=trained('motion')
        self.mat=basis()
        self.limit,self.cut=limit,cut
    @torch.inference_mode()
    def __call__(self,x,current,plans):
        a,p=len(x['native']),len(plans)
        if not a*p:return x['native'].expand(p,-1,-1,-1,-1),x['native_prob'].expand(p,-1,-1)
        f=shared(x,current,plans)
        agent=x['agent_features'].expand(p,-1,-1).flatten(0,1)
        z,l=self.net(f,agent)
        prob=l.softmax(1)
        y=x['native'][None]+expand(z,self.mat).view(p,a,6,80,2)
        ctrl,s=self.motion(f,agent)
        scores=s.masked_fill(s.softmax(1)<self.cut,-torch.inf)
        result=select(y.flatten(0,1),prob,ctrl,scores,self.mat,self.limit)
        return result.view(p,a,6,80,2),prob.view(p,a,6)
