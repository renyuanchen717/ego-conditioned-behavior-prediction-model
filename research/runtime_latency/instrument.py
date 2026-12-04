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
    # Paired audit shares only the time-budgeted native proposal. Predictions
    # and downstream decisions are still computed afresh on both sides.
    mode = os.environ.get("VE_PROPOSAL_AUDIT")
    if mode and index == 0:
        import pickle
        from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
        live = self.prior.compute_planner_trajectory
        def paired(inp):
            proposal = live(inp)
            folder = Path(os.environ["VE_PROPOSAL_DIR"]) / out.name
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / (str(index) + ".pkl")
            if mode == "record":
                with path.open("xb") as f:
                    pickle.dump(proposal.get_sampled_trajectory(), f)
                return proposal
            with path.open("rb") as f:
                return InterpolatedTrajectory(pickle.load(f))
        self.prior.compute_planner_trajectory = paired
        if os.getenv("VE_PAIR_FORECAST"):
            self.config["capture_iterations"] = list(range(int(os.environ["PREFIX_STEPS"])))
            predict = self.forecast.predict
            def paired_predict(features, plan, ctx, ids):
                result = predict(features, plan, ctx, ids)
                key = (list(ids), plan.dtype, plan.shape, hashlib.sha256(plan.numpy().tobytes()).hexdigest())
                folder = Path(os.environ["VE_PROPOSAL_DIR"]) / out.name
                path = folder / ("forecast-" + str(index) + ".pkl")
                if mode == "record":
                    with path.open("xb") as f:
                        pickle.dump((key, result), f)
                    return result
                with path.open("rb") as f:
                    frozen_key, frozen_result = pickle.load(f)
                assert key == frozen_key, "actor IDs or candidate conditioning plans differ"
                return frozen_result
            self.forecast.predict = paired_predict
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
    states = result.get_sampled_trajectory()
    full = np.asarray([[s.time_us, *s.rear_axle.serialize(),
                        *s.dynamic_car_state.rear_axle_velocity_2d.array,
                        *s.dynamic_car_state.rear_axle_acceleration_2d.array,
                        s.dynamic_car_state.angular_velocity, s.dynamic_car_state.angular_acceleration,
                        s.tire_steering_angle, s.dynamic_car_state.tire_steering_rate, s.is_in_auto_mode]
                       for s in states], dtype="<f8")
    with (out/'end_to_end.jsonl').open('a') as f:
        f.write(json.dumps(dict(step=index, full_digest=hashlib.sha256(full.tobytes()).hexdigest(), seconds=dt, cpu_seconds=cpu_s, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, trajectory=hashlib.sha256(arr.tobytes()).hexdigest()))+'\n')
    index += 1
    if index == int(os.environ.get('PREFIX_STEPS','18')):
        (out/'complete.json').write_text(json.dumps(dict(prefix_steps=index)))
        os._exit(0)
    return result
AbstractPlanner.compute_trajectory = timed
runner = Path(os.environ['ECP_ROOT'])/'research/interplan_ve/run.py'
sys.path.insert(0,str(runner.parent))
runpy.run_path(str(runner),run_name='__main__')
