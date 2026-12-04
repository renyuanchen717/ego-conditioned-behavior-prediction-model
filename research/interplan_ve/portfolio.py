"""Rank a Vec-QMDP reference alongside tracked route and clearance proposals."""
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import os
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
        self.static_map_cache=({}, {})

    def scene_context(self,inp):
        self.signal_history.append((inp.history.current_state[0].time_point.time_s,list(inp.traffic_light_data)))
        self.signal_history=self.signal_history[-21:]
        self.ctx,self.scene_origin=context(inp,self._map_api,self.signal_history,self.static_map_cache)

    @torch.inference_mode()
    def extract_features(self):
        ids=self.ctx['metadata']['ordered_track_ids']
        try:
            return self.frozen.extract(self.ctx,max_targets=len(ids),target_types=(1,2,3))
        except ValueError as exc:
            if str(exc)!='No history-selected targets':raise
            return None

    @torch.inference_mode()
    def prepare_prediction(self,inp):
        pending=getattr(self,'pending_features',None)
        if pending is None:
            self.scene_context(inp)
            self.f=self.extract_features()
        else:
            self.f=pending.result()
        self.target_ids=self.f['metadata']['track_ids'] if self.f is not None else []
        arrays=self.pack_belief(None,None)
        names=('pred_traj_x','pred_traj_y','pred_traj_v','pred_traj_theta','pred_traj_theta_cos','pred_traj_theta_sin','pred_pi')
        for name,value in zip(names,arrays):
            getattr(self,name)[:]=value

class VERoutePortfolio(ResearchPlanner):
    requires_scenario=False

    def initialize(self,initialization):
        if os.environ.get("VE_SCENE_TF32"):torch.backends.cuda.matmul.allow_tf32=True
        super().initialize(initialization)
        self.prior=PriorProposal(8.,.1,SimpleNamespace(token='online'))
        self.prior.array_reference=bool(os.environ.get("VE_ARRAY_REFERENCE"))
        self.prior.initialize(initialization)
        self.prior.frozen=self.frozen
        from scene_process import SceneProcess
        self.scene_process = SceneProcess() if os.environ.get('VE_SCENE_PROCESS') else None
        self.relation_worker=ThreadPoolExecutor(max_workers=1) if os.environ.get("VE_PARALLEL_RELATION") else None
        self.native_worker=ThreadPoolExecutor(max_workers=1) if os.environ.get("VE_NATIVE_OVERLAP") else None
        self.scene_worker=ThreadPoolExecutor(max_workers=1) if os.environ.get('VE_SCENE_OVERLAP') else None

    def __getstate__(self):
        return {'_compute_trajectory_runtimes':self._compute_trajectory_runtimes}

    def compute_planner_trajectory(self,inp):
        if self.scene_worker is None:
            self.vec_reference=self.prior.compute_planner_trajectory(inp)
            return super().compute_planner_trajectory(inp)
        ego=inp.history.current_state[0]
        self.prior.scene_context(inp)
        self.prior.pending_features=(self.scene_worker.submit(self.scene_process.extract,self.prior.ctx)
                                     if self.scene_process else self.scene_worker.submit(self.prior.extract_features))
        self.pending_input=inp
        self.pending_native=None
        relation=self.forecast.relation
        try:
            # Resolve map queries on the simulator thread before transferring read-only arrays.
            decoded=relation.roadgraph(self.base._map_api,ego.center.point,self.prior.scene_origin)
            ctx=self.prior.ctx
            def prepare_relation():
                if self.relation_worker is None:
                    features=self.prior.pending_features.result()
                    ids=features['metadata']['track_ids'] if features is not None else []
                else:
                    # EForecast.prepare reads the scene graph and IDs only. Match
                    # FrozenFeatures ordering, including its float32 distance and ID tie-break.
                    agent=ctx['data']['agent']
                    all_ids=ctx['metadata']['ordered_track_ids']
                    ego_index=all_ids.index(ctx['metadata']['ego_track_id'])
                    current=agent.current_observed.numpy()
                    types=agent.type.numpy()
                    xy=agent.position[:,10,:2]
                    distance=((xy-xy[ego_index])**2).sum(-1).numpy()
                    indices=[i for i in range(len(all_ids)) if current[i] and types[i] in (1,2,3) and i!=ego_index]
                    ids=[all_ids[i] for i in sorted(indices,key=lambda i:(float(distance[i]),all_ids[i]))]
                    features=None
                if ids:
                    relation.prepared_roads=decoded
                    try:
                        self.forecast.prepare(features,ctx,ids,self.base._map_api,ego,self.prior.scene_origin)
                    finally:
                        relation.prepared_roads=None
                return ids
            executor=self.relation_worker or self.scene_worker
            self.pending_relation=executor.submit(prepare_relation)
            if self.native_worker:
                self.pending_native=self.native_worker.submit(self.prior.compute_planner_trajectory,inp)
            return super().compute_planner_trajectory(inp)
        finally:
            try:
                if self.pending_native is not None:self.pending_native.result()
                self.prior.pending_features.result()
                if getattr(self,'pending_relation',None) is not None:self.pending_relation.result()
            finally:
                self.pending_relation=None
                self.prior.pending_features=None
                self.pending_input=None

    def prior_for_scoring(self,inp,lights):
        f=self.prior.f if self.prior.f is not None else {'metadata':{'track_ids':[]}}
        return self.prior.ctx,self.prior.scene_origin,f

    def generate(self,ego,obs,lights):
        raw,short,full=super().generate(ego,obs,lights)
        need_alternate_lane = False
        if self.blockers:
            from pass_approach import approach_credit
            # A searched path can be geometrically feasible while the controller
            # cannot follow it. Check the physical rollouts before expanding lanes.
            need_alternate_lane = not self.lattice_indices or not np.any(
                approach_credit(self,ego,obs,full)[self.lattice_indices] > .25
            )
        if need_alternate_lane:
            from rad_topology import PaperRAD
            if not hasattr(self, 'passing_paths'):
                self.passing_paths = PaperRAD(self.init.map_api, self.init.route_roadblock_ids,
                                              np.empty((0, 81, 3)))
            proposals = self.passing_paths.generate(ego, obs, lights)
            indices = [i for i, meta in enumerate(proposals['metadata'])
                       if meta['topology'] != 'route']
            if indices:
                tracked_extra = proposals['tracked'][indices]
                b = self.base
                geometry = self.new_scorer()
                geometry._reset(tracked_extra[:, :41], ego, b._observation, b._centerline,
                                b._route_lane_dict, b._drivable_area_map, b._map_api)
                geometry._calculate_ego_area()
                geometry._calculate_drivable_area_compliance()
                geometry._calculate_driving_direction_compliance()
                viable = (geometry._multi_metrics[1:] > 0).all(axis=0)
                indices = np.asarray(indices)[viable]
                if len(indices):
                    # Prefer alternatives with genuinely different controller rollouts.
                    # Sample planar separation in metres at 1, 2, 3 and 4 seconds.
                    samples = proposals['tracked'][indices, 10:41:10, :2]
                    old = full[:, 10:41:10, :2]
                    def separation(a, b):
                        return np.linalg.norm(a - b, axis=-1).max(axis=-1)
                    distance = separation(samples[:, None], old[None]).min(axis=1)
                    keep = []
                    while len(keep) < 12 and distance.max() > .5:
                        i = int(distance.argmax())
                        keep.append(indices[i])
                        distance = np.minimum(distance, separation(samples, samples[i]))
                    if keep:
                        extra = proposals['tracked'][keep]
                        raw = np.concatenate((raw, proposals['raw'][keep]))
                        full = np.concatenate((full, extra))
                        short = np.concatenate((short, extra[:, :short.shape[1]]))
        if self.scene_worker is not None:
            self.vec_reference=(self.pending_native.result() if self.pending_native is not None
                                else self.prior.compute_planner_trajectory(self.pending_input))
        states=self.vec_reference if self.prior.array_reference else ego_states_to_state_array(self.vec_reference.get_sampled_trajectory())
        assert states.shape==(81,raw.shape[2]) and np.isfinite(states).all()
        tracked=self.simulator.simulate_proposals(states[None],ego)
        return (np.concatenate((raw,states[None])),np.concatenate((short,tracked[:,:short.shape[1]])),np.concatenate((full,tracked)))
