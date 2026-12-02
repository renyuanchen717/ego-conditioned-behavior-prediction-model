"""VE-hybrid: native prior and candidate-specific E-NDPNet full distributions."""
import os,random,threading,time,json
from pathlib import Path
import numpy as np
import torch
from ndp_mode_adapter.frozen_features import FrozenFeatures
from direct_dm2i_live_context import context
from direct_dm2ip_forecast import build_inputs
from endpnet import EForecast

class PredictionMixin:
    def set_random_seed(self,seed=42):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        self._alignment_buffers={}
    def aligned_array(self,shape,dtype=np.float32):
        dt=np.dtype(dtype);n=int(np.prod(shape));raw=np.empty(n*dt.itemsize+64,dtype=np.uint8)
        off=(-raw.ctypes.data)%64;a=raw[off:off+n*dt.itemsize].view(dt).reshape(shape);a.fill(0)
        self._alignment_buffers[a.ctypes.data]=raw
        return a
    def getQCNet(self):
        # Retained upstream initialization method name; QCNet is not loaded.
        self.frozen=FrozenFeatures(os.environ['NDPNET_CHECKPOINT'],'cuda')
        self.conditioner=EForecast();self.signal_history=[];self.prediction_lock=threading.Lock()
        import python_planner.vec_qmdp_closed_planner as backend
        backend.SetConditionalPredictor(self.conditional_predictions)
    @torch.inference_mode()
    def prepare_prediction(self,inp):
        self.signal_history.append((inp.history.current_state[0].time_point.time_s,list(inp.traffic_light_data)))
        self.signal_history=self.signal_history[-21:]
        self.ctx,self.scene_origin=context(inp,self._map_api,self.signal_history)
        ids=self.ctx['metadata']['ordered_track_ids'];a=self.ctx['data']['agent']
        eligible=[u for i,u in enumerate(ids) if u!='ego' and a.current_observed[i] and int(a.type[i]) in (1,2,3)]
        self.f=None;self.target_ids=[]
        if eligible:
            self.f=self.frozen.extract(self.ctx,max_targets=len(ids),target_types=(1,2,3))
            assert self.f['metadata']['checkpoint_hash']==self.conditioner.backbone_hash
            self.target_ids=self.f['metadata']['track_ids']
            self.conditioner.prepare(self.f,self.ctx,self.target_ids,self._map_api,inp.history.current_state[0],self.scene_origin)
        arr=self.pack_belief(None,None)
        for name,value in zip(['pred_traj_x','pred_traj_y','pred_traj_v','pred_traj_theta','pred_traj_theta_cos','pred_traj_theta_sin','pred_pi'],arr):
            getattr(self,name)[:]=value
        self._ve_step=inp.iteration.index
        self._ve_calls=0
        self._conditional_cache={}
        self.heartbeat('prior_ready')
    def heartbeat(self,phase):
        p=Path(os.environ['VE_OUTPUT'])/'heartbeat.json'
        p.write_text(json.dumps(dict(time=time.time(),step=getattr(self,'_ve_step',0),phase=phase,conditional_batches=getattr(self,'_ve_calls',0))))
    def pack_belief(self,mu,prob):
        # [192,6,48], current point + 40 futures at 0.2s; padding repeats final state.
        xy=np.zeros((192,6,48,2),np.float32);speed=np.zeros((192,6,48),np.float32);yaw=speed.copy();pi=np.zeros((192,6),np.float32)
        lookup={u:i for i,u in enumerate(self.target_ids)}
        if self.f is not None:
            if mu is None:mu=self.f['mu'].numpy();prob=self.f['log_w'].exp().numpy()
            origins=self.f['origin'].numpy()+self.scene_origin-np.array([self._offset_x,self._offset_y])
            angles=self.f['yaw'].numpy()
        for j,(uid,ag) in enumerate(self._exo_agents.items()):
            if j>=192:break
            xy[j,:,0]=[ag.X,ag.Y];yaw[j,:,0]=ag.heading;speed[j,:,0]=ag.speed
            if uid in lookup:
                k=lookup[uid];c,s=np.cos(angles[k]),np.sin(angles[k]);rot=np.array([[c,s],[-s,c]])
                future=mu[k,:,1::2]@rot+origins[k]
                xy[j,:,1:41]=future;pi[j]=prob[k]
                delta=np.diff(xy[j,:,:41],axis=1);v=np.linalg.norm(delta,axis=-1)/.2
                h=np.arctan2(delta[...,1],delta[...,0])
                for t in range(40):yaw[j,:,t+1]=np.where(v[:,t]>.1,h[:,t],yaw[j,:,t])
                speed[j,:,1:41]=v
            else:
                # Non-predicted static objects stay static; moving missing targets
                # retain explicit CV fallback rather than disappear from occupancy.
                vel=np.array([ag._velocity_x,ag._velocity_y]) if ag._dynamic else np.zeros(2)
                xy[j,:,1:41]=xy[j,:,0,None,:]+np.arange(1,41)[None,:,None]*.2*vel
                speed[j,:,1:41]=np.linalg.norm(vel);yaw[j,:,1:41]=ag.heading;pi[j]=1/6
            xy[j,:,41:]=xy[j,:,40,None];speed[j,:,41:]=speed[j,:,40,None];yaw[j,:,41:]=yaw[j,:,40,None]
        arrays=[xy[...,0],xy[...,1],speed,yaw,np.cos(yaw),np.sin(yaw),pi]
        # Owned contiguous, 64-byte aligned buffers survive callback use in C++.
        out=[]
        for value in arrays:
            n=value.size;raw=np.empty(n*4+64,np.uint8);off=(-raw.ctypes.data)%64
            arr=raw[off:off+n*4].view(np.float32).reshape(value.shape);arr[:]=value
            if not np.isfinite(arr).all():raise ValueError('Nonfinite VE belief')
            out.append(arr)
        if self._exo_agents and not np.allclose(pi[:min(len(self._exo_agents),192)].sum(-1),1,atol=1e-5):raise ValueError('Invalid probability normalization')
        return tuple(out)
    @torch.inference_mode()
    def conditional_predictions(self,plans,thread_id):
        with self.prediction_lock:
            self._ve_calls+=1;self.heartbeat('conditional_prediction')
            plans=np.asarray(plans,np.float32)
            if plans.ndim!=3 or plans.shape[1:]!=(81,3):raise ValueError(f'Unexpected published candidates {plans.shape}')
            # Published candidates are centers in fixed-origin coordinates. NDPNet input
            # uses world axes about current rear-axle origin, also centers.
            times=np.arange(1,81)*.1;fine=np.empty((len(plans),80,2),np.float32)
            for k,p in enumerate(plans):
                for dim in range(2):fine[k,:,dim]=np.interp(times,np.arange(81)*.1,p[:,dim])
            fine+=np.array([self._offset_x,self._offset_y])-self.scene_origin
            keys=[p.tobytes() for p in fine]
            missing=list(dict.fromkeys(k for k in keys if k not in self._conditional_cache))
            if not missing:return [self._conditional_cache[k] for k in keys]
            fine=np.stack([fine[keys.index(k)] for k in missing])
            if self.f is None:return None
            f=self.f;native=f['mu'];pn=f['log_w'].exp();gate=np.asarray(self.conditioner.relations['ego_influencer'],bool)
            if not gate.any():return None
            x,kept=build_inputs(f,self.ctx,torch.from_numpy(fine[0]));sel=torch.tensor([kept.index(u) for u in self.target_ids],device='cuda')
            results=[]
            for start in range(0,len(fine),2):
                n=min(2,len(fine)-start)
                b={k:v[None].expand(n,*v.shape).cuda() for k,v in x.items()};b['ego_plan']=torch.from_numpy(fine[start:start+n]).cuda()
                y=self.conditioner.model(b);means=y['new'].index_select(1,sel).cpu();probs=y['probability'].index_select(1,sel).cpu()
                for j in range(n):
                    mu=native.clone();prob=pn.clone();mu[gate]=means[j,gate];prob[gate]=probs[j,gate]
                    assert torch.equal(mu[~gate],native[~gate]) and torch.equal(prob[~gate],pn[~gate])
                    results.append(self.pack_belief(mu.numpy(),prob.numpy()))
            self._conditional_cache.update(zip(missing,results))
            self.heartbeat('conditional_ready')
            return [self._conditional_cache[k] for k in keys]
