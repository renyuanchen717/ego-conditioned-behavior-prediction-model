import os,numpy as np
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.batch_lqr import BatchLQRTracker
rng=np.random.default_rng(8)
t=BatchLQRTracker()
library=os.environ['VE_LATERAL_LIBRARY']
for n in (0,1,32,100):
    args=(rng.normal(size=(n,3)),rng.normal(size=(n,10)),rng.normal(size=(n,10)))
    os.environ.pop('VE_LATERAL_LIBRARY',None);ref=t._lateral_lqr_controller(*args)
    os.environ['VE_LATERAL_LIBRARY']=library
    res=t._lateral_lqr_controller(*args)
    print(n,np.max(abs(ref-res),initial=0));np.testing.assert_array_equal(ref,res)
