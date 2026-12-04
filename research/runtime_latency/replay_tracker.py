"""Replay identical frozen proposals and the actual initial ego state through both trackers."""
import importlib.util
import json
import os
from pathlib import Path
import time
import numpy as np
import bootstrap
import sys
repo=Path(os.environ['ECP_ROOT'])
sys.path[:0]=[str(repo/'research/interplan_ve'),os.environ['VE_WORK']+'/backend',
             str(repo/'planners/ve_hybrid/evaluated_snapshot/runtime_interplan80'),
             str(repo/'planners/ve_hybrid/runtime'),str(repo/'research'),str(repo/'third_party/tuplan_garage')]
spec=importlib.util.spec_from_file_location('ve_predictor',repo/'planners/ve_hybrid/runtime/ve_predictor.py')
predictor=importlib.util.module_from_spec(spec)
sys.modules['ve_predictor']=predictor
spec.loader.exec_module(predictor)
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation import batch_lqr
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

work=Path(os.environ['VE_WORK'])
source=next((work/'multi-clearance-tree/third_party/tuplan_garage').rglob('batch_lqr_utils.py'))
spec=importlib.util.spec_from_file_location('frozen_lqr_utils',source)
reference=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
fit_name='get_velocity_curvature_profiles_with_derivatives_from_poses'
fit=getattr(batch_lqr,fit_name)
library=os.environ['VE_LATERAL_LIBRARY']
rows=[]
for file in sorted((work/'runtime-output/profile').glob('*/first_step.npz')):
    token=file.parent.name
    original=next((work/'experiments/multiple-clearances').rglob(token+'.msgpack.xz'))
    sample=SimulationLog.load_data(original).simulation_history.data[0]
    raw=np.load(file)['raw']
    timings=[[],[]]
    for arm in (0,1,1,0,0,1):
        if arm:
            os.environ['VE_LATERAL_LIBRARY']=library
            setattr(batch_lqr,fit_name,fit)
        else:
            os.environ.pop('VE_LATERAL_LIBRARY',None)
            setattr(batch_lqr,fit_name,getattr(reference,fit_name))
        simulator=PDMSimulator(TrajectorySampling(num_poses=80,interval_length=.1))
        start=time.perf_counter()
        result=simulator.simulate_proposals(raw,sample.ego_state)
        timings[arm].append(time.perf_counter()-start)
        if not arm: expected=result
        else: np.testing.assert_array_equal(result,expected)
    rows.append(dict(token=token,candidates=len(raw),values=result.size,exact=True,
                     frozen_s=timings[0],native_s=timings[1]))
print(json.dumps(rows,indent=2))
