"""Compensate lateral tracking error of an observed pass using the frozen vehicle model."""
import numpy as np


def correct(raw, tracked, simulator, ego):
    target = raw[:,:,:2]
    heading = raw[:,:,2]
    normal = np.stack([-np.sin(heading),np.cos(heading)],axis=-1)
    output = raw.copy()
    simulated = tracked
    shift = np.zeros(raw.shape[:2])
    for _ in range(2):
        residual = np.sum((target-simulated[:,:,:2])*normal,axis=-1)
        padded = np.pad(residual,((0,0),(2,2)),mode='edge')
        smooth = sum(padded[:,i:i+raw.shape[1]]*w for i,w in enumerate((1,2,3,2,1)))/9.
        shift = np.clip(shift+.7*smooth,-1.,1.)
        shift[:,0] = 0.
        output[:,:,:2] = target+shift[:,:,None]*normal
        tangent = np.gradient(output[:,:,:2],axis=1)
        moving = np.linalg.norm(tangent,axis=-1)>.02
        output[:,:,2] = np.where(moving,np.arctan2(tangent[:,:,1],tangent[:,:,0]),heading)
        output[:,0,2] = heading[:,0]
        simulated = simulator.simulate_proposals(output,ego)
    return output,simulated
