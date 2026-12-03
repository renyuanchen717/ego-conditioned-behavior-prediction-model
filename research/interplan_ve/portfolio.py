"""Rank a Vec-QMDP reference alongside tracked route and clearance proposals."""
from types import SimpleNamespace
import numpy as np
import torch
from planner import VEHybridPlanner
from research_planner import ResearchPlanner
from direct_dm2i_live_context import context
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array

class PriorProposal(VEHybridPlanner):
    def getQCNet(self):
        # A fresh simulator process constructs this planner once. The native
        # backend uses its prior for the proposal; the outer selector conditions
        # on each candidate after all proposal families are available.
        self.signal_history=[]

    @torch.inference_mode()
    def prepare_prediction(self,inp):
        ego=inp.history.current_state[0]
        self.signal_history.append((ego.time_point.time_s,list(inp.traffic_light_data)))
        self.signal_history=self.signal_history[-21:]
        self.ctx,self.scene_origin=context(inp,self._map_api,self.signal_history)
        ids=self.ctx['metadata']['ordered_track_ids']
        try:
            self.f=self.frozen.extract(self.ctx,max_targets=len(ids),target_types=(1,2,3))
        except ValueError as exc:
            if str(exc)!='No history-selected targets':raise
            self.f=None
        self.target_ids=self.f['metadata']['track_ids'] if self.f is not None else []
        arrays=self.pack_belief(None,None)
        names=('pred_traj_x','pred_traj_y','pred_traj_v','pred_traj_theta','pred_traj_theta_cos','pred_traj_theta_sin','pred_pi')
        for name,value in zip(names,arrays):
            getattr(self,name)[:]=value

class VERoutePortfolio(ResearchPlanner):
    requires_scenario=False

    def initialize(self,initialization):
        super().initialize(initialization)
        self.prior=PriorProposal(8.,.1,SimpleNamespace(token='online'))
        self.prior.initialize(initialization)
        self.prior.frozen=self.frozen

    def __getstate__(self):
        return {'_compute_trajectory_runtimes':self._compute_trajectory_runtimes}

    def compute_planner_trajectory(self,inp):
        self.vec_reference=self.prior.compute_planner_trajectory(inp)
        return super().compute_planner_trajectory(inp)

    def prior_for_scoring(self,inp,lights):
        f=self.prior.f if self.prior.f is not None else {'metadata':{'track_ids':[]}}
        return self.prior.ctx,self.prior.scene_origin,f

    def generate(self,ego,obs,lights):
        raw,short,full=super().generate(ego,obs,lights)
        states=ego_states_to_state_array(self.vec_reference.get_sampled_trajectory())
        assert states.shape==(81,raw.shape[2]) and np.isfinite(states).all()
        tracked=self.simulator.simulate_proposals(states[None],ego)
        return (np.concatenate((raw,states[None])),np.concatenate((short,tracked[:,:short.shape[1]])),np.concatenate((full,tracked)))
