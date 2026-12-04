"""Compare the two real predictor entry points on the same closed-loop inputs."""
import importlib.util,json,os,sys,time,runpy
from pathlib import Path
import numpy as np,torch
work=Path(os.environ['VE_WORK'])
repo=Path(os.environ['ECP_ROOT']);out=Path(os.environ['VE_OUTPUT'])
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
callback=AbstractPlanner.compute_trajectory
def measured(self,inp):
    step=inp.iteration.index
    if step in (5,9,13):
        target=self.forecast
        spec=importlib.util.spec_from_file_location('frozen_forecast',work/'multi-clearance-tree/research/optimized_forecast.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        ref=module.BatchedForecast.predict.__get__(target)
        fast=target.predict
        def paired(*args):
            a=ref(*args);b=fast(*args)
            modes=np.array_equal(a[1],b[1])
            err=float(np.max(abs(a[0]-b[0])))
            runs=[[],[]]
            for j in range(8):
                for arm in ((0,1) if j%2==0 else (1,0)):
                    torch.cuda.synchronize();start=time.perf_counter_ns()
                    (ref,fast)[arm](*args);torch.cuda.synchronize()
                    runs[arm].append((time.perf_counter_ns()-start)/1e6)
            rec=dict(step=step,plans=len(args[1]),agents=len(args[3]),reactors=int(np.sum(target.relations['ego_influencer'])),modes_match=modes,max_position_error_m=err,frozen_ms=runs[0],optimized_ms=runs[1])
            with (out/'paired.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            return a
        target.predict=paired
        try:result=callback(self,inp)
        finally:target.predict=fast
    else:result=callback(self,inp)
    if step==13:
        (out/'complete.json').write_text(json.dumps(dict(steps=14)));os._exit(0)
    return result
AbstractPlanner.compute_trajectory=measured
runner=repo/'research/interplan_ve/run.py';sys.path.insert(0,str(runner.parent))
runpy.run_path(str(runner),run_name='__main__')
