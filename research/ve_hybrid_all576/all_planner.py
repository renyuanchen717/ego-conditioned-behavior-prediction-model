"""One simulator per process. All diagnostics retain the original flat slot IDs."""
import time,os,json,resource,hashlib
from collections import Counter
import numpy as np
import torch
from portfolio import VERoutePortfolio,ego_states_to_state_array
import python_planner.vec_qmdp_closed_planner as backend
from occupancy import indexed

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

class All576(VERoutePortfolio):
    def initialize(self,init):
        super().initialize(init)
        self.all_enabled=self.config.get('all576',False)
        self.check=os.getenv('AUDIT','')=='1'
        self.seq=0
        simulate=self.simulator.simulate_proposals
        def measured(*args,**kwargs):
            t=time.perf_counter()
            result=simulate(*args,**kwargs)
            self.stages['tracking']+=time.perf_counter()-t
            return result
        self.simulator.simulate_proposals=measured

    def compute_planner_trajectory(self,inp):
        start=time.perf_counter()
        self.stages=dict(occupancy=0.,tracking=0.,conditional_erd=0.)
        self.forecast.actual_batch=None
        self.forecast.retries=0
        out=super().compute_planner_trajectory(inp)
        elapsed=time.perf_counter()-start
        with (self.output/'runtime.jsonl').open('a') as fp:
            print(json.dumps(dict(iteration=self.iteration-1,elapsed=elapsed,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,**self.stages)),file=fp)
        limit=int(os.getenv('PREFIX_STEPS','0'))
        if limit and self.iteration>=limit:
            (self.output/'prefix.ok').write_text(str(limit))
            os._exit(0)
        return out

    def extend(self,ego,raw,short,full):
        before=time.perf_counter()
        v,values,w,static,emergency,short_stop,seq,tree,gen,copy_s=backend.AllProposals()
        self.seq+=1
        assert seq==self.seq and v.shape==((0 if static else 576),81,5)
        assert np.isfinite(v).all() and np.isfinite(values).all()
        self.stages.update(tree=tree,vec_generation=gen,export=copy_s+time.perf_counter()-before)
        self.winner=w
        self.rewards=values
        self.names=['pdm_idm']*self.pdm_count+['stop']*(self.road_brake_idx-self.pdm_count)+['road_brake']
        self.names+=['detour']*len(self.lattice_indices)
        self.names+=['topology']*(len(raw)-len(self.names))
        assert len(self.names)==len(raw) and self.lattice_indices==[k for k,x in enumerate(self.names) if x=='detour']
        self.nrule=len(raw)
        self.branch='static_motion' if static else 'normal'
        self.override='emergency' if emergency else 'short_stop' if short_stop else None
        if static or not self.all_enabled:
            refs=ego_states_to_state_array(self.vec_reference.get_sampled_trajectory())[None]
            if not self.all_enabled and os.getenv('REPLAY_FIRST') and self.iteration==0:
                from pathlib import Path
                folder=Path(os.environ['VE_WORK']).parent/'VE_eval/results'/self.output.parent.name/self.output.name
                refs=np.load(folder/'first_step.npz')['raw'][-1:]
            self.names.append('static' if static else 'winner')
        else:
            assert 0<=w<576 and values.shape==(576,)
            refs=np.zeros((576,81,raw.shape[-1]),dtype=raw.dtype)
            pos=v.astype(np.float64)
            rac=self.prior._vehicle.rear_axle_to_center
            refs[:,:,0]=pos[:,:,0]-rac*np.cos(pos[:,:,2])+self.prior._offset_x
            refs[:,:,1]=pos[:,:,1]-rac*np.sin(pos[:,:,2])+self.prior._offset_y
            refs[:,:,2]=pos[:,:,2]
            refs[:,:,3]=pos[:,:,3]
            refs[:,:,5]=pos[:,:,4]
            if not self.override:
                actual=ego_states_to_state_array(self.vec_reference.get_sampled_trajectory())
                np.testing.assert_allclose(refs[w],actual,atol=1e-8,rtol=0)
            if self.check:
                for k in [0,71,72,575,w]:
                    states=self.prior._build_trajectory(v[k].tolist(),ego.time_point.time_us)
                    np.testing.assert_allclose(refs[k],ego_states_to_state_array(states),atol=1e-8,rtol=0)
                    assert states[-1].time_point.time_us==ego.time_point.time_us+8000000
            self.names+=['vec']*576
        # Exact memoization of the entire 81 x 11 reference only. Never merge
        # a rule row, even if its geometry matches a Vec proposal.
        lookup={}
        take=[]
        inverse=[]
        tail=(len(raw)+len(refs))%self.forecast.batch_size
        for idx,row in enumerate(refs):
            # Keep a short final CUDA batch exactly as originally scheduled.
            key=row.tobytes() if idx<len(refs)-tail else idx
            if key not in lookup:
                lookup[key]=len(take)
                take.append(idx)
            inverse.append(lookup[key])
        self.take=np.r_[np.arange(len(raw)),len(raw)+np.asarray(take)]
        self.inverse=np.r_[np.arange(len(raw)),len(raw)+np.asarray(inverse)]
        self.forecast.memo=(self.take,self.inverse) if self.all_enabled else None
        track=self.simulator.simulate_proposals(refs[take],ego)[inverse]
        if self.check and self.all_enabled and self.iteration==0:
            direct=self.simulator.simulate_proposals(refs,ego)
            np.testing.assert_array_equal(track,direct)
            np.testing.assert_array_equal(refs,refs[take][inverse])
        assert np.isfinite(track).all()
        np.testing.assert_allclose(track[:,0,:2],np.broadcast_to(ego.rear_axle.point.array,track[:,0,:2].shape),atol=1e-7,rtol=0)
        return np.concatenate((raw,refs)),np.concatenate((short,track[:,:41])),np.concatenate((full,track))

    def expand_scores(self,s,states,ego):
        import copy
        whole=copy.copy(s)
        whole._states=states
        whole._num_proposals=len(states)
        for key in ('_progress_raw','_collision_time_idcs','_ttc_time_idcs','_ego_coords','_ego_polygons','_ego_areas'):
            setattr(whole,key,getattr(s,key)[self.inverse])
        whole._multi_metrics=s._multi_metrics[:,self.inverse].copy()
        whole._weighted_metrics=s._weighted_metrics[:,self.inverse].copy()
        if self.lattice_indices:whole._multi_metrics[2,self.lattice_indices]=1.
        self.scorer=whole
        return self.goal_scores(whole._aggregate_scores(),states,ego)

    def score(self,states,ego,observation):
        if not self.all_enabled or len(states)!=len(self.names):
            return super().score(states,ego,observation)
        s=self.new_scorer()
        b=self.base
        s.score_proposals(states[self.take],ego,observation,b._centerline,b._route_lane_dict,b._drivable_area_map,b._map_api)
        self.compact_cv=s
        result=self.expand_scores(s,states,ego)
        if self.check and self.iteration==0:
            whole=self.scorer
            self.scorer=self.new_scorer()
            expected=super().score(states,ego,observation)
            np.testing.assert_allclose(result,expected,atol=1e-10,rtol=0)
            for key in ('_multi_metrics','_weighted_metrics','_collision_time_idcs','_ttc_time_idcs','_progress_raw'):
                np.testing.assert_allclose(getattr(whole,key),getattr(self.scorer,key),rtol=0,atol=1e-10)
            self.scorer=whole
        return result

    def conditional_scores(self,states,ego,predictions,ids,objects,cv_scorer=None):
        if not self.all_enabled or cv_scorer is None:
            return super().conditional_scores(states,ego,predictions,ids,objects,cv_scorer)
        import copy
        assert len(states)==len(predictions)==len(self.names)
        assert not set(ids)-set(self.base._observation[0].tokens)-set(self.base._observation.collided_track_ids)
        s=copy.copy(self.compact_cv)
        s._multi_metrics=s._multi_metrics.copy()
        s._weighted_metrics=s._weighted_metrics.copy()
        s._collision_time_idcs=np.full(len(self.take),np.inf)
        s._ttc_time_idcs=np.full(len(self.take),np.inf)
        s._observation=indexed(self.base._observation,predictions[self.take],ids,objects,self.stages)
        s._calculate_no_at_fault_collision()
        s._calculate_ttc()
        score=self.expand_scores(s,states,ego)
        if self.check and self.iteration==0:
            whole=self.scorer
            ref=super().conditional_scores(states,ego,predictions,ids,objects,cv_scorer)
            np.testing.assert_allclose(score,ref,rtol=0,atol=1e-10)
            for name in ('_multi_metrics','_weighted_metrics','_collision_time_idcs','_ttc_time_idcs','_progress_raw'):
                np.testing.assert_allclose(getattr(whole,name),getattr(self.scorer,name),rtol=0,atol=1e-10)
            self.scorer=whole
            (self.output/'scoring.ok').write_text(str(len(score)))
        return score

    def report(self,r,raw,track,trajectory,initial,conditional):
        i=r['selected']
        assert len(r['scores'])==len(self.names)==len(raw)
        src=self.names[i]
        k=i-self.nrule if src=='vec' else None
        if not r['brake']:
            actual=ego_states_to_state_array(trajectory.get_sampled_trajectory())
            np.testing.assert_allclose(actual[:,:3],raw[i,:,:3],atol=1e-7,rtol=0)
        geo=raw[:,:,:3].copy()
        geo[geo==0]=0
        distinct=len({a.tobytes() for a in geo})
        r.update(memo_rows=len(self.take),source=src,counts=dict(Counter(self.names)),slot=k,rule_count=self.nrule,
                 internal_winner=self.winner,override=self.override,branch=self.branch,unique=distinct,
                 unique_vec=len({a.tobytes() for a in geo[self.nrule:]}) if src!='static' and self.branch=='normal' else 0,
                 selected_id=f'vec:{k//72}:{k%72}' if k is not None else f'{src}:{i}',
                 rank=1+int((self.rewards>self.rewards[k]).sum()) if k is not None else None,
                 changed_safety=bool(initial!=i or r['brake']),initial=int(initial),
                 conditional_ranking=not np.array_equal(np.argsort(-conditional,kind='stable'),np.argsort(-np.array(r['cv_scores']),kind='stable')),
                 chunk=self.forecast.actual_batch,oom_retries=self.forecast.retries,
                 tracking_error_m=float(np.linalg.norm(track[i,:,:2]-raw[i,:,:2],axis=-1).mean()))
        if self.check or not self.all_enabled:
            r.update(raw_hash=digest(raw),track_hash=digest(track),selected_hash=digest(raw[i]))
        if self.all_enabled and not self.check:
            for key in ['multi_metrics','weighted_metrics','raw_progress_m','goal_reward','collision_times_s','ttc_times_s','scores','cv_scores','nearfield_cv_safe','parked_contact_s','approach_credit']:
                r.pop(key,None)
        self.stages.update(self.prior.timer)
        self.stages.update(r['timing'])
        self.stages['rule_generation']=max(0.,r['timing']['generation']-self.stages['tracking']-self.stages['export'])
        self.stages['conditional_scoring']=max(0.,r['timing']['scoring']-self.stages['occupancy'])
