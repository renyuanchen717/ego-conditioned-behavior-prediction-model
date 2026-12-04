import numpy as np,time
from nuplan.common.actor_state.state_representation import StateSE2
from tuplan_garage.planning.simulation.planner.pdm_planner.utils import pdm_path
rng=np.random.default_rng(3407)
native=pdm_path._native
assert native is not None
for repeated in (False, True):
    data=np.cumsum(rng.normal(size=(512,3)),axis=0)
    if repeated:data[1:20]=data[0]
    path=pdm_path.PDMPath([StateSE2(*x) for x in data])
    samples=[rng.uniform(-20,path.length+5,size=n) for n in (1,5,80,512)]
    samples.append(np.r_[path._progress,np.nan,0,np.inf,-np.inf])
    for q in samples:
        pdm_path._native=None
        expected=path.interpolate(q,as_array=True)
        pdm_path._native=native
        np.testing.assert_array_equal(expected,path.interpolate(q,as_array=True))
    q=samples[1]
    for fn in (None,native):
        pdm_path._native=fn
        start=time.perf_counter()
        for _ in range(5000):path.interpolate(q,as_array=True)
        print(repeated,'native',fn is not None,'us',(time.perf_counter()-start)*200,flush=True)
