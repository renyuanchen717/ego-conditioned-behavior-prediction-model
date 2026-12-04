import os, runpy, sys, json, cProfile, time, resource, hashlib
from pathlib import Path
import numpy as np
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
original = AbstractPlanner.compute_trajectory
out = Path(os.environ['VE_OUTPUT'])
index = 0
def timed(self, inp):
    global index
    profile = cProfile.Profile() if index == 6 and os.environ.get('PROFILE') else None
    trace = None
    if os.environ.get("CUDA_TRACE") and index == 7:
        import torch
        trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True)
        trace.__enter__()
    cpu_start = time.process_time()
    if profile: profile.enable()
    start = time.perf_counter()
    result = original(self, inp)
    dt = time.perf_counter()-start
    cpu_s = time.process_time()-cpu_start
    if trace:
        trace.__exit__(None,None,None)
        trace.export_chrome_trace(str(out/'cuda-trace.json'))
    if profile:
        profile.disable()
        profile.dump_stats(str(out/'step.prof'))
    arr = np.array([[s.time_us,*s.rear_axle.serialize(),*s.dynamic_car_state.rear_axle_velocity_2d.array] for s in result.get_sampled_trajectory()])
    with (out/'end_to_end.jsonl').open('a') as f:
        f.write(json.dumps(dict(step=index, seconds=dt, cpu_seconds=cpu_s, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, trajectory=hashlib.sha256(arr.tobytes()).hexdigest()))+'\n')
    index += 1
    if index == int(os.environ.get('PREFIX_STEPS','18')):
        (out/'complete.json').write_text(json.dumps(dict(prefix_steps=index)))
        os._exit(0)
    return result
AbstractPlanner.compute_trajectory = timed
runner = Path(os.environ['ECP_ROOT'])/'research/interplan_ve/run.py'
sys.path.insert(0,str(runner.parent))
runpy.run_path(str(runner),run_name='__main__')
