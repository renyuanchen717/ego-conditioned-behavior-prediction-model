import numpy as np,time
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.profile_gram import gram
rng=np.random.default_rng(7)
for stride in [1,2]:
    n=80
    a=np.repeat(rng.normal(size=(52,n*stride,1)),n,axis=2)
    a[:,:,0]=rng.normal(size=a.shape[:2])
    a*=np.repeat(np.tri(n),stride,axis=0)
    ref=lambda:np.einsum('bji,bjk->bik',a,a)
    for f in (ref,lambda:gram(a)):
        st=time.perf_counter()
        for _ in range(10): r=f()
        print(stride,(time.perf_counter()-st)/10)
    np.testing.assert_array_equal(r,ref())
