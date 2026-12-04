import ctypes
import os
import numpy as np
from ..utils.pdm_geometry_utils import normalize_angle

lib=ctypes.CDLL(os.environ['VE_IDM_LIBRARY'])
buffer=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.rollout_idm.argtypes=[buffer]*6+[ctypes.c_size_t]*6+[ctypes.c_double]
lib.rollout_idm.restype=None

def rollout(g,indices,first,last,separate):
    manager=g._proposal_manager
    path=manager[indices[0]].path
    policy=manager.longitudinal_policies
    longitudinal=[manager[i].longitudinal_idx for i in indices]
    params=np.column_stack([a[longitudinal] for a in (policy._target_velocities,policy._min_gap_to_lead_agent,policy._headway_time,policy._accel_max,policy._decel_max)])
    if len(path._progress)<2 or np.any(params[:,0]<=0) or list(indices)!=list(range(indices[0],indices[-1]+1)):
        return False
    span=slice(indices[0],indices[-1]+1)
    motion=g._state_idm_array[span]
    leaders=g._leading_agent_array[span]
    state=g._state_array[span]
    count,ticks,channels=state.shape
    assert 0<first<=last<ticks and motion.shape==(count,ticks,2) and leaders.shape==(count,ticks,3)
    assert path._states_se2_array.shape==(len(path._progress),3) and channels>=3
    step=first
    while step<=last:
        if separate and step%g._leading_agent_update==0:
            for i in indices:g._update_leading_agents([i],step)
        else:g._update_leading_agents(indices,step)
        end=min(last,step+g._leading_agent_update-step%g._leading_agent_update-1)
        lib.rollout_idm(motion,leaders,state,params,path._progress,path._states_se2_array,
                        len(path._progress),count,ticks,channels,step,end,g._sample_interval)
        poses=state[:,step:end+1,:3]
        poses[...,2]=normalize_angle(poses[...,2])
        poses[np.isnan(poses)]=0
        step=end+1
    return True
