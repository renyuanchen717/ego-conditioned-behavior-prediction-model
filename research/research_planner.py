"""Matched PDM candidate/scorer experiments with explicit conditional occupancy."""
import copy,json,os,time
from pathlib import Path
import numpy as np
import shapely
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import get_drivable_area_map
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_ego_states
import bootstrap
from cached_generation import cache_generation


def predicted_observation(base, trajectories, ids, objects):
    """Replace only forecast polygons; retain current objects, lights and background."""
    result=copy.copy(base)
    result._occupancy_maps=[]
    lookup={token:i for i,token in enumerate(ids)}
    for k,occupancy in enumerate(base._occupancy_maps):
        polygons=occupancy._geometries.copy()
        t=k*base._observation_sample_res
        for token,j in lookup.items():
            if token not in occupancy.token_to_idx:continue
            x,y,heading=trajectories[j,t]
            obj=objects[token]
            offsets=np.array([[1,1],[-1,1],[-1,-1],[1,-1],[1,1]])*np.array([obj.box.length,obj.box.width])/2
            c,s=np.cos(heading),np.sin(heading)
            corners=offsets@np.array([[c,s],[-s,c]])+[x,y]
            polygons[occupancy.token_to_idx[token]]=shapely.polygons(corners)
        result._occupancy_maps.append(PDMOccupancyMap(occupancy.tokens,polygons))
    return result

def predicted_observation_vectorized(base,trajectories,ids,objects,max_time_index=None,cache=None):
    result=copy.copy(base);result._occupancy_maps=[]
    occupancy_maps=base._occupancy_maps
    if max_time_index is not None:
        occupancy_maps=occupancy_maps[:max_time_index//base._observation_sample_res+1]
        trajectories=trajectories[:,:max_time_index+1]
        result._global_to_local_idcs=base._global_to_local_idcs[:max_time_index+1]
    dimensions=np.array([[objects[t].box.length,objects[t].box.width] for t in ids])
    offsets=np.array([[1,1],[-1,1],[-1,-1],[1,-1],[1,1]])[None,None]*dimensions[:,None,None]/2
    heading=trajectories[:,:,2];c,s=np.cos(heading),np.sin(heading)
    rotation=np.stack([c,s,-s,c],-1).reshape(*heading.shape,2,2)
    corners=offsets@rotation+trajectories[:,:,:2,None].transpose(0,1,3,2)
    if cache is None:cache={}
    if 'indices' not in cache:
        cache['indices']=[]
        for occupancy in occupancy_maps:
            pairs=[(occupancy.token_to_idx[token],i) for i,token in enumerate(ids) if token in occupancy.token_to_idx]
            cache['indices'].append(np.asarray(pairs,dtype=int).reshape(-1,2).T)
    polygons=np.empty(heading.shape,dtype=object)
    for i,token in enumerate(ids):
        key=(token,trajectories[i].tobytes())
        if key not in cache:cache[key]=shapely.polygons(corners[i])
        polygons[i]=cache[key]
    for k,(occupancy,(dest,source)) in enumerate(zip(occupancy_maps,cache['indices'])):
        updated=copy.copy(occupancy)
        geometry=occupancy._geometries.copy()
        geometry[dest]=polygons[source,k*base._observation_sample_res]
        updated._geometries=geometry
        updated._str_tree=shapely.STRtree(geometry,node_capacity=occupancy._node_capacity)
        result._occupancy_maps.append(updated)
    return result


class ResearchPlanner(AbstractPlanner):
    requires_scenario=False
    def __init__(self):
        self.config=json.loads(Path(os.environ['RESEARCH_CONFIG']).read_text())
        self.output=bootstrap.OUTPUT
        self.iteration=0
        self.signals=[]
        self.sampling=TrajectorySampling(num_poses=80,interval_length=.1)
        self.score_sampling=TrajectorySampling(num_poses=round(self.config['horizon']*10),interval_length=.1)
    def __getstate__(self):
        # nuPlan SimulationLog is an analysis artifact, not a model checkpoint.
        state=self.__dict__.copy()
        state.pop('frozen',None);state.pop('forecast',None)
        state['requires_reinitialize']=True
        return state
    def name(self):return 'Research_'+self.config['name']
    def observation_type(self):return DetectionsTracks
    def generate_planner_report(self,clear_stats=True):
        (self.output/'latency_wall.json').write_text(json.dumps(self._compute_trajectory_runtimes))
        return super().generate_planner_report(clear_stats)
    def initialize(self,initialization):
        self.init=initialization
        base_config=OmegaConf.load(bootstrap.REPO/'planners/rtvg/planner.yaml').pdm_closed_planner
        if 'lateral_offsets' in self.config:base_config.lateral_offsets=self.config['lateral_offsets']
        if os.environ.get('VE_CENTER_IDM')=='center':base_config.lateral_offsets=[]
        if 'map_radius' in self.config:base_config.map_radius=float(self.config['map_radius'])
        if os.environ.get('VE_SPEED_FRACTIONS'):
            fractions=[float(x) for x in os.environ['VE_SPEED_FRACTIONS'].split(',')]
            assert fractions==sorted(set(fractions)) and all(0<x<=1 for x in fractions)
            base_config.idm_policies.speed_limit_fraction=fractions
        self.base=instantiate(base_config)
        self.base.initialize(initialization)
        if self.config.get('full_observation'):
            self.base._observation._map_radius=None
            # PDM also applies per-type count caps after its radius filter.
            # Each simulation has its own process; remove caps for this planner.
            from tuplan_garage.planning.simulation.planner.pdm_planner.observation import pdm_object_manager as object_manager
            for kind in object_manager.MAX_DYNAMIC_OBJECTS:
                object_manager.MAX_DYNAMIC_OBJECTS[kind]=2**31-1
            object_manager.MAX_STATIC_OBJECTS=2**31-1
        if 'observation_sample_res' in self.config:
            observation=self.base._observation
            resolution=int(self.config['observation_sample_res']);assert resolution in (1,2)
            observation._observation_sample_res=resolution
            observation._global_to_local_idcs=[i//resolution for i in range(observation._observation_samples+resolution)]
        self.simulator=PDMSimulator(self.sampling)
        self.scorer=self.new_scorer()
        if self.config['prediction'] not in ('cv','official'):
            from ndp_mode_adapter.frozen_features import FrozenFeatures
            from endpnet import EForecast
            self.frozen=FrozenFeatures(os.environ['NDPNET_CHECKPOINT'],'cuda')
            if self.config.get('optimized_prediction'):
                from optimized_forecast import BatchedForecast
                self.forecast=BatchedForecast(self.config.get('batch_size',16),self.config.get('verify_optimization',False))
            else:self.forecast=EForecast()
            if self.config.get('relation_batch_size'):
                from optimized_relation import BatchedRelation
                del self.forecast.relation
                self.forecast.relation=BatchedRelation(os.environ['M2I_CHECKPOINT'],self.config['relation_batch_size'],self.config.get('verify_relation',False))
            if self.config.get('fast_relation'):
                from fast_relation import FastRelation
                del self.forecast.relation
                self.forecast.relation=FastRelation(os.environ['M2I_CHECKPOINT'],self.config.get('verify_relation',False),self.config.get('skip_unused_raster',False),self.config.get('packed_relation',False),self.config.get('skip_raster_preprocessing',False))
    def sync(self):
        # All prediction outputs consumed by the CPU have explicit transfers.
        # Avoid waiting on unrelated GPU work while candidate generation is running.
        if not os.environ.get('VE_HOST_STAGE_TIMING') and self.config['prediction'] not in ('cv','official'):
            torch.cuda.synchronize()
    @cache_generation
    def generate(self,ego,obs,lights):
        b=self.base
        if b._iteration==0:
            b._route_roadblock_correction(ego)
            if os.environ.get('VE_IDM_LEADER_INTERVAL'):
                b._generator._leading_agent_update=int(os.environ['VE_IDM_LEADER_INTERVAL'])
                assert b._generator._leading_agent_update>=1
        b._drivable_area_map=get_drivable_area_map(b._map_api,ego,b._map_radius)
        from mapped_surface import mapped_surface
        b._drivable_area_map.surface = mapped_surface(b, ego)
        b._observation.update(ego,obs,lights,b._route_lane_dict)
        if self.config.get('adaptive_topology'):
            from rule_candidates import stationary_blockers,refresh_paths
            b._update_proposal_manager(ego)
            self.blockers=stationary_blockers(b,ego,obs,include_static=self.config.get('static_blockers',False))
            self.topology_active=getattr(self,'topology_active',False) or bool(self.blockers)
            if self.config.get('fine_offsets_when_blocked') and self.topology_active:
                b._lateral_offsets=[-1.,-.5,.5,1.]
            from rule_candidates import parallel_goal_lane
            self.goal_topology_active=self.config.get('goal_topology',False) and parallel_goal_lane(b,ego,self.init.mission_goal)
            if self.config.get('goal_graph'):
                from goal_graph import GoalLaneGraph
                if not hasattr(self,'goal_graph'):self.goal_graph=GoalLaneGraph(b,self.init.mission_goal)
                self.goal_graph_current_cost=self.goal_graph.current_cost(b,ego)
                self.goal_topology_active=(self.goal_graph_current_cost or 0)>0
            self.added_lanes=refresh_paths(b,ego,True,self.config.get('persist_adjacent_paths',False),self.config.get('adjacent_connectors',False)) if self.topology_active or self.goal_topology_active else []
        elif self.config.get('refresh_topology'):
            from rule_candidates import refresh_paths
            self.added_lanes=refresh_paths(b,ego,self.config.get('adjacent_lanes',False),self.config.get('persist_adjacent_paths',False),self.config.get('adjacent_connectors',False))
        else:b._update_proposal_manager(ego)
        if os.environ.get('VE_ROUTE_PROPOSALS') and not os.environ.get('VE_CENTER_IDM'):
            # Direct speed profiles are supplemental to the native traffic-aware proposal.
            from rule_candidates import free_flow_references
            current_speed=float(ego.dynamic_car_state.speed)
            limit=float(b._proposal_manager.max_target_velocity)
            speeds=(min(limit,current_speed),limit)
            raw=free_flow_references(b,ego,11,offsets=(0.,),relative=True,smooth=True,target_speeds=speeds)
            fast=True
        else:
            prefix=b._generator.generate_proposals(ego,b._observation,b._proposal_manager).copy()
            # Exact upstream four-second tracking, before extending reference trajectories.
            fast=self.config.get('fast_generation',False)
            if fast:assert self.config.get('consistent_tracking')
            tracked4=None if fast else b._simulator.simulate_proposals(prefix,ego)
            times=list(b._generator._time_point_list)
            if fast:
                generator=b._generator
                from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_generator import rollout
                for indices in generator._get_lateral_batch_dict().values():
                    if rollout is not None and rollout(generator,indices,41,80,True):
                        continue
                    for t in range(41,81):
                        # Keep upstream single-candidate leader state semantics.
                        for i in indices:generator._update_leading_agents([i],t)
                        generator._update_idm_states(indices,t)
                        generator._update_states_se2(indices,t)
                generator._time_point_list=[TimePoint(ego.time_point.time_us+i*100000) for i in range(81)]
            else:
                for i in range(len(prefix)):
                    b._generator._time_point_list=list(times)
                    b._generator.generate_trajectory(i)
            raw=b._generator._state_array.copy()
            assert np.array_equal(raw[:,:41],prefix[:,:41])
        stopping = self.config.get('stopping_candidates')
        if fast and stopping:
            from rule_candidates import stopping_references
            extra = stopping_references(b, ego, raw.shape[-1], hard_stop=self.config.get('hard_stop', False))
            raw = np.concatenate([raw, extra])
        from road_recovery import braking_reference
        self.road_brake_idx = len(raw)
        raw = np.concatenate((raw, braking_reference(ego, raw.shape[-1])[None]))
        tracked8=self.simulator.simulate_proposals(raw,ego)
        if fast:tracked4=tracked8[:,:41].copy()
        if stopping and not fast:
            from rule_candidates import stopping_references
            extra=stopping_references(b,ego,raw.shape[-1],hard_stop=self.config.get('hard_stop',False))
            full_extra=self.simulator.simulate_proposals(extra,ego)
            tracked4=np.concatenate([tracked4,full_extra[:,:41] if fast else b._simulator.simulate_proposals(extra,ego)])
            tracked8=np.concatenate([tracked8,full_extra])
            raw=np.concatenate([raw,extra])
        bypass_enabled=self.config.get('free_flow_candidates',False)
        self.bypass_geometry={}
        if self.config.get('crosswise_blocker_bypass'):
            from rule_candidates import crosswise_blockers
            self.crosswise_blocker_ids=crosswise_blockers(b,ego,obs,getattr(self,'blockers',[]),lights)
            bypass_enabled=bypass_enabled and bool(self.crosswise_blocker_ids)
        if bypass_enabled and ego.dynamic_car_state.speed<(12. if self.config.get('proactive_bypass') else 4.) and (not self.config.get('free_flow_when_blocked') or getattr(self,'blockers',[])):
            from rule_candidates import free_flow_references
            if self.config.get('geometry_bypass'):
                from rule_candidates import geometry_bypass_references
                extra,self.bypass_geometry=geometry_bypass_references(b,ego,obs,self.crosswise_blocker_ids,raw.shape[-1])
            else:extra=free_flow_references(b,ego,raw.shape[-1],relative=self.config.get('relative_free_flow',False),smooth=self.config.get('smooth_bypass',False),offsets=self.config.get('bypass_offsets',[-3.,-2.,-1.,0.,1.,2.,3.]))
            if len(extra):
                full_extra=self.simulator.simulate_proposals(extra,ego)
                tracked4=np.concatenate([tracked4,full_extra[:,:41] if fast else b._simulator.simulate_proposals(extra,ego)])
                tracked8=np.concatenate([tracked8,full_extra]);raw=np.concatenate([raw,extra])
        self.lattice_indices=[];self.lattice_diagnostic={}
        if self.config.get('lattice_detour'):
            from lattice_detour import references
            extra,self.lattice_diagnostic=references(self,ego,obs,lights,raw.shape[-1])
            if len(extra):
                from track_correction import correct
                full_extra=self.simulator.simulate_proposals(extra,ego)
                corrected, tracked_corrected = correct(extra,full_extra,self.simulator,ego)
                extra = np.concatenate((extra, corrected))
                full_extra = np.concatenate((full_extra, tracked_corrected))
                self.lattice_indices=list(range(len(raw),len(raw)+len(extra)))
                tracked4=np.concatenate([tracked4,full_extra[:,:41]])
                tracked8=np.concatenate([tracked8,full_extra]);raw=np.concatenate([raw,extra])
        self.creep_indices = []
        if (self.config.get('low_speed_creep') and ego.dynamic_car_state.speed < 2.
                and np.linalg.norm(tracked8[:,40,:2]-tracked8[:,0,:2],axis=1).max() < 5.):
            from rule_candidates import approaching_red_signal, free_flow_references
            if not approaching_red_signal(b, ego, lights):
                extra = free_flow_references(b, ego, raw.shape[-1], offsets=(0.,),
                                             smooth=True, target_speeds=(1.5, 2.5))
                self.creep_indices = list(range(len(raw), len(raw)+len(extra)))
                tracked = self.simulator.simulate_proposals(extra, ego)
                tracked4 = np.concatenate([tracked4, tracked[:,:41]])
                tracked8 = np.concatenate([tracked8, tracked])
                raw = np.concatenate([raw, extra])
        assert np.isfinite(raw).all() and np.isfinite(tracked8).all(), 'Invalid candidate rollout'
        b._iteration+=1
        return raw,tracked4,tracked8
    def new_scorer(self):
        from robust_ttc import ResearchScorer
        return ResearchScorer(self.score_sampling,self.config.get('minimum_ttc_overlap_area',0.),self.config.get('ttc_weight'),self.config.get('smooth_low_progress',False))
    def score(self,states,ego,observation):
        b=self.base
        scores=self.scorer.score_proposals(states,ego,observation,b._centerline,b._route_lane_dict,b._drivable_area_map,b._map_api)
        if self.config.get('lattice_relax_direction') and getattr(self,'lattice_indices',[]):
            assert len(states)>max(self.lattice_indices), 'Direction exception requires full candidate pool'
            self.scorer._multi_metrics[2,self.lattice_indices]=1.
            scores=self.scorer._aggregate_scores()
        return self.goal_scores(scores,states,ego)
    def goal_scores(self,scores,states,ego):
        weight=float(self.config.get('goal_weight',0.))
        lateral=float(self.config.get('goal_lateral_weight',0.)) if getattr(self,'goal_topology_active',False) else 0.
        graph_weight=float(self.config.get('goal_graph_weight',0.)) if getattr(self,'goal_topology_active',False) and self.config.get('goal_graph') else 0.
        if not weight and not lateral and not graph_weight:
            self.goal_reward=np.zeros(len(scores))
            return scores.copy()
        goal=self.init.mission_goal.point.array
        gain=np.linalg.norm(ego.rear_axle.point.array-goal)-np.linalg.norm(states[:,-1,:2]-goal,axis=-1)
        quality=np.clip(gain/max(float(gain.max()),.1),0,1)
        normal=np.array([-np.sin(self.init.mission_goal.heading),np.cos(self.init.mission_goal.heading)])
        lane_gain=abs((ego.rear_axle.point.array-goal)@normal)-np.abs((states[:,-1,:2]-goal)@normal)
        lane_quality=np.clip(lane_gain/max(float(lane_gain.max()),.1),0,1)
        self.goal_reward=weight*quality+lateral*lane_quality
        if graph_weight:self.goal_reward+=graph_weight*self.goal_graph.reward(self.base,ego,states,self.goal_graph_current_cost)
        base_weight=7+float(self.config['ttc_weight']) if 'ttc_weight' in self.config else 12
        return (base_weight*scores+self.scorer._multi_metrics.prod(axis=0)*self.goal_reward)/(base_weight+weight+lateral+graph_weight)
    def choose(self,scores):
        selected=int(np.argmax(scores))
        tied=np.flatnonzero(scores==scores[selected])
        if self.config.get('progress_tie') and scores[selected]>0:
            selected=max(tied,key=lambda i:(float(self.scorer._progress_raw[i]),-int(i)))
        if self.config.get('risk_tie') and scores[selected]==0:
            selected=max(tied,key=lambda i:(float(np.prod(self.scorer._multi_metrics[1:,i])),float(min(self.scorer._collision_time_idcs[i],80)),float(min(self.scorer._ttc_time_idcs[i],80)),-int(i)))
        return int(selected)
    def conditional_scores(self,states,ego,predictions,ids,objects,cv_scorer=None):
        if self.config.get('full_observation'):
            missing=set(ids)-set(self.base._observation[0].tokens)-set(self.base._observation.collided_track_ids)
            assert not missing, f'Valid forecasts missing from scorer occupancy: {missing}'
        shared=None
        if self.config.get('reuse_scoring') and cv_scorer is not None:
            # Same proposals, map and ego state in this callback. Traffic-dependent
            # collision and TTC values must start from fresh infraction times.
            assert cv_scorer._states is states and cv_scorer._initial_ego_state is ego
            shared=copy.copy(cv_scorer)
            shared._collision_time_idcs=np.full(len(states),np.inf)
            shared._ttc_time_idcs=np.full(len(states),np.inf)
        elif self.config.get('reuse_scoring'):
            b=self.base
            shared=self.new_scorer()
            shared._reset(states,ego,b._observation,b._centerline,b._route_lane_dict,b._drivable_area_map,b._map_api)
            shared._calculate_ego_area()
            shared._calculate_driving_direction_compliance()
            shared._calculate_drivable_area_compliance()
            shared._calculate_progress()
            shared._calculate_is_comfortable()
        groups={}
        count=len(states);progress=np.zeros(count);collision=np.zeros(count);ttc=np.zeros(count)
        sparse=(cv_scorer is not None and shared is not None and self.base._observation._observation_sample_res==1
                and self.config.get('vectorized_occupancy') and not os.environ.get('VE_EXHAUSTIVE_SCORING'))
        if sparse:
            from forecast_envelopes import relevant_forecasts
            mask=relevant_forecasts(shared,self.base._observation,predictions,ids,objects)
            mm=cv_scorer._multi_metrics.copy();ww=cv_scorer._weighted_metrics.copy()
            progress=cv_scorer._progress_raw.copy()
            collision=cv_scorer._collision_time_idcs.copy();ttc=cv_scorer._ttc_time_idcs.copy()
        else:
            mask=np.ones((count,len(ids)),bool);mm=ww=None
        horizon=self.score_sampling.num_poses+10 if self.config.get('compact_occupancy') else predictions.shape[2]
        for i,p in enumerate(predictions):
            targets=tuple(np.flatnonzero(mask[i]))
            if sparse and not targets:continue
            key=(targets,p[list(targets),:horizon].tobytes())
            groups.setdefault(key,[]).append(i)
        caches={}
        for (targets,_),indices in groups.items():
            factory=predicted_observation_vectorized if self.config.get('vectorized_occupancy') else predicted_observation
            kwargs={'max_time_index':self.score_sampling.num_poses+9} if self.config.get('compact_occupancy') else {}
            if factory is predicted_observation_vectorized:kwargs['cache']=caches.setdefault(targets,{})
            occupancy=factory(self.base._observation,predictions[indices[0],list(targets)], [ids[j] for j in targets],objects,**kwargs)
            if self.config.get('verify_occupancy') and self.iteration<5:
                reference=predicted_observation(self.base._observation,predictions[indices[0]],ids,objects)
                expected=self.score(states[indices],ego,reference)
                measured=self.score(states[indices],ego,occupancy)
                np.testing.assert_allclose(expected,measured,rtol=0,atol=1e-12)
                for a,b in zip(reference._occupancy_maps,occupancy._occupancy_maps):
                    assert shapely.equals_exact(a._geometries,b._geometries,1e-8).all()
            if shared is None:
                self.score(states[indices],ego,occupancy)
                s=self.scorer
            else:
                s=copy.copy(shared);s._num_proposals=len(indices);s._observation=occupancy
                for name in ['_states','_ego_coords','_ego_polygons','_ego_areas','_progress_raw','_collision_time_idcs','_ttc_time_idcs']:
                    setattr(s,name,getattr(shared,name)[indices].copy())
                s._multi_metrics=shared._multi_metrics[:,indices].copy()
                s._weighted_metrics=shared._weighted_metrics[:,indices].copy()
                if getattr(shared, "_ttc_source_states", None) is states:
                    s._ttc_source_states = s._states
                    s._ttc_projections = shared._ttc_projections[indices]
                s._calculate_no_at_fault_collision();s._calculate_ttc()
            if mm is None:
                mm=np.zeros((len(s._multi_metrics),count));ww=np.zeros((len(s._weighted_metrics),count))
            mm[:,indices]=s._multi_metrics;ww[:,indices]=s._weighted_metrics;progress[indices]=s._progress_raw
            collision[indices]=s._collision_time_idcs;ttc[indices]=s._ttc_time_idcs
        if shared is not None:self.scorer=shared
        self.scorer._multi_metrics=mm;self.scorer._weighted_metrics=ww;self.scorer._progress_raw=progress
        self.scorer._collision_time_idcs=collision;self.scorer._ttc_time_idcs=ttc
        if self.config.get('lattice_relax_direction') and getattr(self,'lattice_indices',[]):
            self.scorer._multi_metrics[2,self.lattice_indices]=1.
        return self.goal_scores(self.scorer._aggregate_scores(),states,ego)
    @torch.inference_mode()
    def decode_plans(self, tracked8, ego, obs, origin, features, ctx, ids, reactors, cv_selected):
        from planner_experiments.risk import headings
        objects={o.track_token:o for o in obs.tracked_objects.tracked_objects}
        plan=tracked8[:,1:,:3].copy();vp=ego.car_footprint.vehicle_parameters
        plan[:,:,:2]+=vp.rear_axle_to_center*np.stack([np.cos(plan[:,:,2]),np.sin(plan[:,:,2])],-1)
        plan[:,:,:2]-=origin
        if self.config.get('shared_forecast_ablation'):
            plan[:]=plan[cv_selected].copy()
        budget=int(os.environ.get('VE_FORECAST_PLANS','0'))
        representatives=[cv_selected]
        if 0<budget<len(plan) and reactors:
            # Farthest-first coverage over the same absolute eight-second XY series.
            nearest=np.full(len(plan),np.inf)
            groups=np.zeros(len(plan),dtype=int)
            while True:
                distance=np.linalg.norm(plan[:,:,:2]-plan[representatives[-1],:,:2],axis=-1).max(axis=1)
                groups[distance<nearest]=len(representatives)-1
                nearest=np.minimum(nearest,distance)
                if len(representatives)>=budget or nearest.max()==0:break
                representatives.append(int(nearest.argmax()))
            decoded,mode=self.forecast.predict(features,torch.tensor(plan[representatives],dtype=torch.float32),ctx,ids)
            local=decoded[groups]
            choices=np.asarray(mode)[groups]
        else:
            representatives=list(range(len(plan)))
            local,choices=self.forecast.predict(features,torch.tensor(plan,dtype=torch.float32),ctx,ids)
        yaw=features['yaw'].numpy();c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.stack([c,s,-s,c],-1).reshape(-1,2,2)
        world=np.einsum('bnti,nij->bntj',local,rotation)+features['origin'].numpy()[None,:,None]+origin
        current=np.array([[objects[u].center.x,objects[u].center.y] for u in ids]);angles=np.array([objects[u].center.heading for u in ids])
        xy=np.concatenate((np.broadcast_to(current[None,:,None,:],(*world.shape[:2],1,2)),world),axis=2)
        angle=headings(world,current,angles)
        angle=np.concatenate((np.broadcast_to(angles[None,:,None],(*angle.shape[:2],1)),angle),axis=2)
        predictions=np.concatenate((xy,angle[...,None]),axis=-1)
        return predictions, choices, representatives

    @torch.inference_mode()
    def compute_planner_trajectory(self,inp):
        started=time.perf_counter();times={}
        if self.config['prediction']=='official':
            trajectory=self.base.compute_planner_trajectory(inp)
            elapsed=time.perf_counter()-started
            record=dict(iteration=self.iteration,selected=None,cv_selected=None,candidates=15,reactors=[],targets=0,scores=[],cv_scores=[],multi_metrics=[],weighted_metrics=[],brake=None,timing={'official_pdm':elapsed},total_s=elapsed)
            with (self.output/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            self.iteration+=1
            return trajectory
        ego,obs=inp.history.current_state;lights=list(inp.traffic_light_data)
        if self.iteration==0 and os.environ.get('RESEARCH_EXPECTED_EGO_XY'):
            np.testing.assert_allclose(ego.rear_axle.point.array,json.loads(os.environ['RESEARCH_EXPECTED_EGO_XY']),rtol=0,atol=1e-4)
            assert ego.time_point.time_us==int(os.environ['RESEARCH_EXPECTED_START_US'])
            location=np.array(json.loads(os.environ['RESEARCH_EXPECTED_OBSTACLE'])[:2])
            nearest=min(np.linalg.norm(o.center.point.array-location) for o in obs.tracked_objects.tracked_objects)
            assert nearest<1., 'Inserted obstacle missing from current observation'
            expected=json.loads(os.environ.get('RESEARCH_EXPECTED_OBSTACLES','[]'))
            errors=[float(min(np.linalg.norm(o.center.point.array-np.array(pose[:2])) for o in obs.tracked_objects)) for pose in expected]
            assert all(error<1. for error in errors),'An inserted obstacle is missing'
            (self.output/'synthetic_setup_check.json').write_text(json.dumps(dict(passed=True,nearest_obstacle_error_m=float(nearest),all_obstacle_errors_m=errors,ego_obstacle_distance_m=float(np.linalg.norm(ego.rear_axle.point.array-location)))))
        raw,tracked4,tracked8=self.generate(ego,obs,lights)
        states=tracked4 if self.config['horizon']==4 and not self.config.get('consistent_tracking') else tracked8[:,:self.score_sampling.num_poses+1]
        assert self.config['horizon']<=7, 'TTC needs 0.9s beyond scoring within the 8s model forecast'
        self.sync();stamp=time.perf_counter();times['generation']=stamp-started
        decode_future=None
        if os.environ.get('VE_ASYNC_DECODE') and getattr(self,'pending_relation',None) is not None:
            ctx,origin,features=self.prior_for_scoring(inp,lights)
            early_ids=features['metadata']['track_ids']
            if early_ids:
                relation_future=self.pending_relation
                def decode_current():
                    if relation_future.result()!=early_ids:raise RuntimeError('Scene and relation target ordering differs')
                    with torch.inference_mode():
                        return self.decode_plans(tracked8,ego,obs,origin,features,ctx,early_ids,self.forecast.last['reactors'],len(tracked8)-1)
                decode_future=self.scene_worker.submit(decode_current)
        cv_scores=self.score(states,ego,self.base._observation)
        cv_selected=self.choose(cv_scores);cv_mm=self.scorer._multi_metrics.copy()
        ttc_consensus = float(self.config.get('cv_ttc_penalty', 0.))
        if ttc_consensus or self.creep_indices:
            from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import WeightedMetricIndex
            cv_ttc = self.scorer._weighted_metrics[WeightedMetricIndex.TTC].copy()
        if ttc_consensus:
            assert 0 < ttc_consensus < 1
        cv_collision_time_idcs=self.scorer._collision_time_idcs.copy()
        self.sync();t=time.perf_counter();times['cv_scoring']=t-stamp;stamp=t
        predictions=None;ids=[];reactors=[]
        if self.config['prediction']!='cv':
            from direct_dm2i_live_context import context
            from planner_experiments.risk import headings
            if hasattr(self,'prior_for_scoring'):
                ctx,origin,features=self.prior_for_scoring(inp,lights)
            else:
                self.signals.append((ego.time_point.time_s,lights));self.signals=self.signals[-21:]
                ctx,origin=context(inp,self.base._map_api,self.signals)
                self.sync();t=time.perf_counter();times['input_preparation']=t-stamp;stamp=t
                try:features=self.frozen.extract(ctx,max_targets=len(ctx['metadata']['ordered_track_ids']),target_types=(1,2,3))
                except ValueError as exc:
                    if str(exc)!='No history-selected targets':raise
                    features={'metadata':{'track_ids':[]}}
            self.sync();t=time.perf_counter();times['backbone']=t-stamp;stamp=t
            objects={o.track_token:o for o in obs.tracked_objects.tracked_objects}
            ids=features['metadata']['track_ids']
            assert all(token in objects for token in ids)
            if ids:
                pending=getattr(self,'pending_relation',None)
                if pending is None:self.forecast.prepare(features,ctx,ids,self.base._map_api,ego,origin)
                else:pending.result()
                reactors=self.forecast.last['reactors']
                if self.config.get('verify_relation'):
                    (self.output/'relation_agreement.json').write_text(json.dumps(self.forecast.relation.agreement,indent=2))
                self.sync();t=time.perf_counter();times['relation']=t-stamp;stamp=t
                if decode_future is None:
                    predictions,choices,representatives=self.decode_plans(tracked8,ego,obs,origin,features,ctx,ids,reactors,cv_selected)
                else:
                    predictions,choices,representatives=decode_future.result()
            self.sync();t=time.perf_counter();times['conditional_inference']=t-stamp;stamp=t
        if predictions is not None:
            scores=self.conditional_scores(states,ego,predictions,ids,objects,cv_scorer=self.scorer)
        else:scores=cv_scores.copy()
        self.sync();t=time.perf_counter();times['scoring']=t-stamp;stamp=t
        assert np.isfinite(scores).all(), 'Non-finite candidate score'
        nearfield_seconds=float(self.config.get('nearfield_cv_collision_s',0.))
        if ttc_consensus and predictions is not None:
            scores *= 1. - ttc_consensus * (1. - cv_ttc)
        nearfield_safe=None
        if nearfield_seconds:
            # Separate robustness version: veto imminent at-fault collisions in
            # the original traffic forecast, while retaining conditional scores.
            # No override trajectory is introduced; all proposals remain in the
            # deterministic maximum-score selection, including zero-score ties.
            assert 0<nearfield_seconds<=self.config['horizon']
            nearfield_safe=cv_collision_time_idcs*self.score_sampling.interval_length>nearfield_seconds
            scores=scores*nearfield_safe
            self.scorer._multi_metrics[0]*=nearfield_safe
            self.scorer._collision_time_idcs=np.minimum(self.scorer._collision_time_idcs,np.where(nearfield_safe,np.inf,cv_collision_time_idcs))
        if self.creep_indices:
            indices = self.creep_indices
            creep_safe = ((cv_ttc[indices] == 1.) & (cv_mm[0,indices] == 1.)
                          & (self.scorer._weighted_metrics[WeightedMetricIndex.TTC,indices] == 1.))
            scores[indices] *= creep_safe
            rejected = np.asarray(indices)[~creep_safe]
            self.scorer._multi_metrics[:,rejected] = 0.
            self.scorer._collision_time_idcs[rejected] = 0.
            self.scorer._ttc_time_idcs[rejected] = 0.
        approach = None
        if self.lattice_indices and self.blockers:
            from pass_approach import approach_credit
            from rule_candidates import approaching_red_signal
            if not approaching_red_signal(self.base, ego, lights):
                approach = approach_credit(self, ego, obs, tracked8)
                eligible = (scores > 0) & (self.scorer._ttc_time_idcs * .1 > 3.)
                scores = scores + self.config['approach_weight'] * approach * eligible
        contact = None
        selected=self.choose(scores)
        if not self.blockers and selected == self.road_brake_idx:
            nominal = np.delete(np.arange(len(scores)), self.road_brake_idx)
            selected = int(nominal[np.argmax(scores[nominal])])
        if self.blockers:
            from parked_guard import first_contact
            contact = first_contact(self,ego,obs,tracked8)
            ttc = self.scorer._ttc_time_idcs * self.score_sampling.interval_length
            if np.isfinite(contact[selected]) or ttc[selected] <= 1.5:
                possible = (scores > 0) & ~np.isfinite(contact) & (ttc > 1.5)
                if possible.any():
                    selected = self.choose(np.where(possible,scores,0.))
                else:
                    # Give dynamic collisions and geometric validity equal standing when
                    # every positive-scoring alternative intersects the parked footprint.
                    dynamic = self.scorer._collision_time_idcs * self.score_sampling.interval_length
                    viable = np.flatnonzero(self.scorer._multi_metrics[1:].prod(axis=0)>0)
                    if len(viable):
                        selected = max(viable, key=lambda i: (min(contact[i],dynamic[i],5.1),min(ttc[i],1.6),scores[i],-i))

        # Refresh the cached geometric pass when none of its tracked speed
        # profiles can clear the obstacle and remain on the mapped road.
        stalled = False
        if contact is not None and self.lattice_indices:
            indices = np.asarray(self.lattice_indices)
            viable = ((scores[indices] > 0) & ~np.isfinite(contact[indices])
                      & (self.scorer._ttc_time_idcs[indices] * self.score_sampling.interval_length > 1.5))
            stalled = not viable.any()
        self.stalled_pass_steps = getattr(self, 'stalled_pass_steps', 0) + 1 if stalled else 0
        self.refresh_pass = self.stalled_pass_steps >= 5
        from road_recovery import edge_excursion
        surface=self.base._drivable_area_map.surface
        exposure=edge_excursion(surface,tracked8[selected:selected+1],ego.car_footprint.vehicle_parameters)
        previous_selection=selected
        if exposure.max() > .12:
            distances=edge_excursion(surface,tracked8,ego.car_footprint.vehicle_parameters)
            collision=self.scorer._collision_time_idcs*self.score_sampling.interval_length
            ttc=self.scorer._ttc_time_idcs*self.score_sampling.interval_length
            safe=(collision>3.) & (ttc>1.5) & (self.scorer._multi_metrics[2]>0)
            if contact is not None:
                safe &= ~np.isfinite(contact)
            clear=safe & (distances.max(axis=1)<.08)
            if np.any(clear):
                candidates=np.flatnonzero(clear)
                selected=max(candidates,key=lambda i:(scores[i],self.scorer._progress_raw[i],-i))
            elif np.any(safe) and exposure[:,:10].max()>.12:
                # Prefer a smaller near-term violation if nominal options all leave the road.
                candidates=np.flatnonzero(safe)
                alternative=min(candidates,key=lambda i:(distances[i,:10].max(),distances[i].max(),-scores[i]))
                if distances[alternative,:10].max()+.05<exposure[:,:10].max():
                    selected=alternative
        if self.config.get('verify_optimization') and self.iteration<5 and predictions is not None:
            ref=self.forecast.reference_result
            reference_world=np.einsum('bnti,nij->bntj',ref,rotation)+features['origin'].numpy()[None,:,None]+origin
            reference_predictions=[]
            for trajectory_ref in reference_world:
                heading_ref=np.concatenate([angles[:,None],headings(trajectory_ref,current,angles)],1)
                xy_ref=np.concatenate([current[:,None],trajectory_ref],1)
                reference_predictions.append(np.concatenate([xy_ref,heading_ref[...,None]],-1))
            reference_scores=self.conditional_scores(states,ego,np.array(reference_predictions),ids,objects)
            np.testing.assert_allclose(scores,reference_scores,rtol=0,atol=1e-10)
            assert selected==int(np.argmax(reference_scores))
            self.forecast.agreement[-1].update(same_winning_candidate=True,max_score_difference=float(abs(scores-reference_scores).max()))
            (self.output/'prediction_agreement.json').write_text(json.dumps(self.forecast.agreement,indent=2))
        mm=self.scorer._multi_metrics.copy();ww=self.scorer._weighted_metrics.copy()
        brake=None
        if self.config.get('emergency_brake',True):brake=self.base._emergency_brake.brake_if_emergency(ego,scores,self.scorer)
        # Return the reference once, as upstream PDM does; simulator tracks it once.
        trajectory=brake if brake is not None else InterpolatedTrajectory(state_array_to_ego_states(raw[selected],[TimePoint(ego.time_point.time_us+i*100000) for i in range(81)],ego.car_footprint.vehicle_parameters))
        self.sync();times['return_preparation']=time.perf_counter()-stamp
        record=dict(iteration=self.iteration,selected=int(selected),cv_selected=int(cv_selected),candidates=len(raw),reactors=reactors,targets=len(ids),scores=scores.tolist(),cv_scores=cv_scores.tolist(),multi_metrics=mm.tolist(),weighted_metrics=ww.tolist(),brake=brake is not None,timing=times,total_s=time.perf_counter()-started)
        record['forecast_plan_count']=len(representatives) if predictions is not None and reactors else 0
        record['road_intervention'] = bool(selected != previous_selection)
        if contact is not None:record['parked_contact_s']=[float(x) if np.isfinite(x) else None for x in contact]
        if approach is not None:record['approach_credit']=approach.tolist()
        if nearfield_safe is not None:record['nearfield_cv_safe']=nearfield_safe.tolist()
        if self.config.get('lattice_detour'):record.update(lattice_indices=self.lattice_indices,lattice_diagnostic=self.lattice_diagnostic)
        if self.config.get('crosswise_blocker_bypass'):record['crosswise_blockers']=self.crosswise_blocker_ids
        if self.config.get('geometry_bypass'):record['bypass_geometry']=self.bypass_geometry
        rollout=tracked8[selected,1:]
        if self.config['prediction']!='cv':
            record['gpu_memory_mib']=dict(allocated=torch.cuda.memory_allocated()/2**20,reserved=torch.cuda.memory_reserved()/2**20,peak=torch.cuda.max_memory_allocated()/2**20)
        record['selected_dynamics']=dict(min_longitudinal_acceleration=float(rollout[:,5].min()),max_longitudinal_acceleration=float(rollout[:,5].max()),max_lateral_acceleration=float(abs(rollout[:,3]*rollout[:,9]).max()),max_steering_angle=float(abs(rollout[:,7]).max()))
        record['candidate_rankings_changed']=bool(not np.array_equal(np.argsort(-scores,kind='stable'),np.argsort(-cv_scores,kind='stable')))
        if predictions is not None:
            record['candidate_forecast_spread_m']=float(np.max(np.linalg.norm(predictions[:,:,:,:2]-predictions[:1,:,:,:2],axis=-1)))
            mode_array=np.asarray(choices)
            record['agents_with_candidate_dependent_top1_mode']=int(np.any(mode_array!=mode_array[:1],axis=0).sum())
        if self.config.get('cache_leader_geometry'):record['generation_cache']=self.generation_cache_stats
        record['raw_progress_m']=self.scorer._progress_raw.tolist()
        record['topology_active']=getattr(self,'topology_active',self.config.get('refresh_topology',False))
        if self.config.get('goal_graph'):
            record['goal_lane_id']=self.goal_graph.goal_id
            record['goal_lane_changes_remaining']=self.goal_graph_current_cost
        record['goal_reward']=getattr(self,'goal_reward',np.array([])).tolist()
        record['goal_topology_active']=getattr(self,'goal_topology_active',False)
        record['observed_blockers']=getattr(self,'blockers',[])
        record['added_lanes']=getattr(self,'added_lanes',[])
        record['collision_times_s']=[float(x*.1) if np.isfinite(x) else None for x in self.scorer._collision_time_idcs]
        record['ttc_times_s']=[float(x*.1) if np.isfinite(x) else None for x in self.scorer._ttc_time_idcs]
        with (self.output/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if self.iteration in self.config.get('capture_iterations',[]):
            np.savez_compressed(self.output/f'replay_step_{self.iteration}.npz',raw=raw,tracked4=tracked4,tracked8=tracked8,predictions=predictions,ids=np.array(ids),scores=scores,cv_scores=cv_scores)
        if self.iteration==0:
            np.savez_compressed(self.output/'first_step.npz',raw=raw,tracked4=tracked4,tracked8=tracked8,predictions=predictions,ids=np.array(ids),scores=scores,cv_scores=cv_scores)
            if self.config.get('verify_integration') and predictions is not None:
                self.controlled_check(states,ego,predictions,ids,objects,cv_scores)
            if self.config['prediction']=='cv' and self.config['horizon']==4 and not self.config.get('refresh_topology') and not self.config.get('stopping_candidates') and not self.config.get('consistent_tracking') and 'lateral_offsets' not in self.config:
                reference=instantiate(OmegaConf.load(bootstrap.REPO/'planners/rtvg/planner.yaml').pdm_closed_planner)
                reference.initialize(self.init)
                expected=reference.compute_planner_trajectory(inp)
                a=np.array([e.rear_axle.serialize() for e in expected.get_sampled_trajectory()])
                b=np.array([e.rear_axle.serialize() for e in trajectory.get_sampled_trajectory()])
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
                (self.output/'upstream_parity.json').write_text(json.dumps({'passed':True,'max_se2_error':float(abs(a-b).max())}))
        self.iteration+=1
        return trajectory

    def controlled_check(self,states,ego,predictions,ids,objects,cv_scores):
        old=self.scorer
        self.scorer=self.new_scorer()
        index=max(range(len(states)),key=lambda i:(float(cv_scores[i]),float(np.linalg.norm(states[i,-1,:2]-states[i,0,:2]))))
        far=predictions[index].copy();far[:,1:,:2]+=10000
        # Keep t=0 observations unchanged. Move one predicted actor across the
        # selected ego's front bumper in the future, with all other inputs fixed.
        hit=far.copy()
        token=next(t for t in ids if t in self.base._observation[0].tokens)
        j=ids.index(token)
        n=len(states[index]);yaw=states[index,:,2]
        hit[j,1:n,:2]=states[index,1:,:2]+3.5*np.stack([np.cos(yaw[1:]),np.sin(yaw[1:])],-1)
        hit[j,1:n,2]=yaw[1:]
        outcomes=[]
        for prediction in (far,hit):
            score=self.conditional_scores(states[index:index+1],ego,prediction[None],ids,objects)
            outcomes.append({'score':float(score[0]),'collision_compliance':float(self.scorer._multi_metrics[0,0]),'weighted':self.scorer._weighted_metrics[:,0].tolist()})
        result={'candidate':index,'token':token,'far':outcomes[0],'crossing':outcomes[1]}
        result['passed']=outcomes[0]['collision_compliance']>outcomes[1]['collision_compliance'] and outcomes[0]['score']>outcomes[1]['score']
        (self.output/'controlled_integration.json').write_text(json.dumps(result,indent=2))
        self.scorer=old
        assert result['passed'],result
