import ctypes
from functools import lru_cache

import numpy as np


@lru_cache(None)
def _kernel(path):
    kernel = ctypes.CDLL(path).rollout
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    kernel.argtypes = [array] * 4 + [ctypes.c_int] * 4 + [array]
    kernel.restype = None
    return kernel


def simulate(path, tracker, model, states, output, iteration, model_dt):
    tracker._compute_reference_velocity_and_curvature_profile(iteration)
    velocity = np.ascontiguousarray(tracker._velocity_profile, dtype=np.float64)
    curvature = np.ascontiguousarray(tracker._curvature_profile, dtype=np.float64)
    batch, poses, width = states.shape
    assert width == 11 and velocity.shape == curvature.shape == (batch, poses - 1)
    params = np.array([
        tracker._discretization_time, model_dt, tracker._wheel_base, model._vehicle.wheel_base,
        tracker._stopping_velocity, tracker._stopping_proportional_gain,
        tracker._q_longitudinal, tracker._r_longitudinal, *np.diag(tracker._q_lateral),
        tracker._r_lateral[0, 0],
        model._accel_time_constant, model._steering_angle_time_constant, model._max_steering_angle,
    ], dtype=np.float64)
    _kernel(path)(np.ascontiguousarray(states, dtype=np.float64), velocity, curvature, output,
                  batch, poses, velocity.shape[1], tracker._tracking_horizon, params)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite PDM rollout")
    return output
