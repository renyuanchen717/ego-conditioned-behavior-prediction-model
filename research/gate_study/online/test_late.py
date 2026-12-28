import numpy as np
import torch
from late import severity,penalize
from planner_experiments.risk import obb_overlap,headings

def check():
    torch.manual_seed(3407)
    b,a=12,5
    ego=torch.randn(b,a,80,3)
    ego[...,:2]*=2
    traj=torch.randn(b,a,6,80,2).cumsum(-2)*.35
    traj[...,48:60,:]=traj[...,47:48,:]
    probs=torch.rand(b,a,6).softmax(-1)
    sizes=torch.rand(a,2)*3+1
    vehicle=(4.8,2.0)
    angle=headings(traj.numpy(),np.zeros(2),np.array(0.))
    e=ego.numpy()[:,:,None,50:]
    overlap,_=obb_overlap(e[...,:2],e[...,2],np.array(vehicle),traj.numpy()[...,50:,:],
                          angle[...,50:],sizes.numpy()[None,:,None,None])
    cost=((overlap[...,1:]&overlap[...,:-1])*np.linspace(1,.5,30)[:-1]).max(-1)
    for t in [.75,1.]:
        truth=(cost*(probs.log()/t).softmax(-1).numpy()).sum(-1).max(-1)
        y=severity(ego,traj,probs,sizes,vehicle,t)
        np.testing.assert_allclose(y.numpy(),truth,atol=2e-6)
    ego.zero_()
    traj.fill_(100)
    traj[...,0:50,:]=0
    traj[...,66,:]=0
    assert severity(ego,traj,probs,sizes,vehicle,1).max()==0
    traj[...,50:52,:]=0
    torch.testing.assert_close(severity(ego,traj,probs,sizes,vehicle,1),torch.ones(b))
    traj.fill_(100)
    traj[...,0,78:,:]=0
    expected=probs[...,0].amax(-1)*(1-.5*28/29)
    torch.testing.assert_close(severity(ego,traj,probs,sizes,vehicle,1),expected)
    np.testing.assert_allclose(penalize(np.array([0.,1.]),np.array([1.,.5]),.05),[0.,.975])
    print('passed: OBB reference, stationary headings, time window, persistence, discount, zero veto')
if __name__=='__main__':check()
