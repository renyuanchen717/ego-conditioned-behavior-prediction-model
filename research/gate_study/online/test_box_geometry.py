"""Reference SAT, onset boundaries and heading/geometry edge cases."""
import torch,numpy as np
from planner_experiments.risk import headings,obb_overlap
from box_geometry import overlap,sustained,risks

def check():
    torch.manual_seed(3407)
    ego=torch.randn(8,4,80,3,dtype=torch.float64)
    y=torch.randn(8,4,6,80,2,dtype=torch.float64).cumsum(-2)*.35
    y[...,38:59,:]=y[...,37:38,:]
    sizes=torch.rand(4,2,dtype=torch.float64)*3+1
    es=(4.8,2.)
    angles=headings(y.numpy(),np.zeros(2),np.array(0.))
    ref,_=obb_overlap(ego.numpy()[:,:,None,:,:2],ego.numpy()[:,:,None,:,2],es,
                      y.numpy(),angles,sizes.numpy()[None,:,None,None])
    np.testing.assert_array_equal(overlap(ego,y,sizes,es),ref)
    hit=torch.zeros(80,dtype=torch.bool)
    hit[49:51]=True
    assert not sustained(hit).any()
    hit[48]=hit[51]=True
    assert sustained(hit).all()
    ego.zero_()
    y.zero_()
    sizes[:]=torch.tensor([4.8,2.])
    p=torch.full((8,4,6),1/6.)
    ego[...,1]=3
    r=risks(ego,y,p,sizes,es)
    assert not r['box'].any() and r['center_top'].all()
    ego[...,2]=torch.pi/2
    assert risks(ego,y,p,sizes,es)['box_top'].all()
    ego.zero_()
    ego[...,0]=4.4
    r=risks(ego,y,p,sizes,es)
    assert r['box_top'].all() and not r['center'].any()
    print('Passed SAT reference, persistence, stationarity, rotations and geometry disagreements.')

if __name__=='__main__':check()
