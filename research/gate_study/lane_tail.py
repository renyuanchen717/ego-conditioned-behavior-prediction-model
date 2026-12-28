"""Branch after 5 seconds. Retain all six trajectories up through frame 50."""
import torch
from lane_model import shape,expand

def tail_weights(mat):
    t=torch.linspace(0,1,31,device=mat.device)[1:]
    return (t*t*(3-2*t))[None,:,None]

def refine(net,b,f,mat):
    y=b['y']
    z=net.correct(f,b['prior'])
    # Interpolate from zero at 5s. Do not taper an existing offset before 5s.
    z[:,:,:5]=0
    adjusted=y+expand(z,mat)
    return torch.where((shape(adjusted)==shape(y))[:,:,None,None],adjusted,y)

def merge(y,p,ctrl,score,mat,limit,threshold,weights,max5=2.5,max8=6):
    # Keep one better-supported trajectory of the same class in every case.
    ar=torch.arange(len(y),device=y.device)
    old=shape(y)
    ref=y[:,:,9::10]
    dist=torch.cdist(ref.flatten(2),ref.flatten(2))/8**.5
    valid=(p[:,:,None]<p[:,None,:])&(old[:,:,None]==old[:,None,:])&(p[:,:,None]<.1)
    gap=dist.masked_fill(~valid,torch.inf).amin(2)
    # Match a complete prefix with a nearby 5-8 s lane continuation.
    d5=torch.cdist(ref[:,:,4],ctrl[:,:,4])
    d8=torch.cdist(ref[:,:,7],ctrl[:,:,7])
    labels=shape(expand(ctrl,mat))
    novel=(labels[:,:,None]!=old[:,None]).all(2)
    eligible=(gap[:,:,None]<=limit)&(d5<max5)&(d8<max8)&novel[:,None]&(score[:,None]>=threshold)
    merit=score[:,None]/(1+gap[:,:,None]+d5+.25*d8)
    value,pair=merit.masked_fill(~eligible,-1).flatten(1).max(1)
    i,j=pair//6,pair%6
    src=y[ar,i]
    target=expand(ctrl[ar,j],mat)
    branch=torch.cat([src[:,:50],torch.lerp(src[:,50:],target[:,50:],weights)],1)
    use=(value>=0)&(shape(branch[:,None])[:,0]==labels[ar,j])
    result=y.clone()
    result[ar,i]=torch.where(use[:,None,None],branch,src)
    return result,use
