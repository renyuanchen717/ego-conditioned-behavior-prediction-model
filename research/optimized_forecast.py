"""Behavior-checked candidate batching and per-step plan-independent context reuse."""
import torch
import numpy as np
from endpnet import EForecast
from ego_inputs import build_inputs

class BatchedForecast(EForecast):
    def __init__(self,batch_size=16,verify=False):
        super().__init__();self.batch_size=batch_size;self.verify=verify;self.calls=0;self.agreement=[]
    @torch.inference_mode()
    def predict(self,f,plans,ctx,target_ids):
        assert f['metadata']['checkpoint_hash']==self.backbone_hash
        index=torch.tensor([f['metadata']['track_ids'].index(u) for u in target_ids],device='cuda')
        native=f['mu'].to('cuda').index_select(0,index);choice=f['log_w'].to('cuda').index_select(0,index).argmax(-1)
        native_top=native[torch.arange(len(index),device='cuda'),choice]
        result=native_top[None].expand(len(plans),-1,-1,-1).clone();choices=choice[None].expand(len(plans),-1).clone()
        reactors=np.flatnonzero(self.relations['ego_influencer']).tolist()
        if reactors:
            gate=torch.tensor(reactors,device='cuda')
            x,kept=build_inputs(f,ctx,plans[0]);x={k:v.to('cuda') for k,v in x.items()}
            sel=torch.tensor([kept.index(u) for u in (target_ids[i] for i in reactors)],device='cuda')
            gpu_plans=plans[:,:,:2].to('cuda')
            original=self.model.context.forward;cached=None
            def shared_context(inputs):
                nonlocal cached
                # Context adapter ignores ego_plan; all other inputs are identical
                # across candidate rows. Sanitation still runs in original forward.
                if cached is None:cached=original({k:v[:1] for k,v in inputs.items()})
                batch=inputs['ego_plan'].shape[0]
                return tuple(v.expand(batch,*v.shape[1:]) for v in cached)
            self.model.context.forward=shared_context
            try:
                for start in range(0,len(plans),self.batch_size):
                    n=min(self.batch_size,len(plans)-start)
                    b={k:v[None].expand(n,*v.shape) for k,v in x.items()};b['ego_plan']=gpu_plans[start:start+n]
                    y=self.model(b,planner_agents=sel);mu=y['new'];pick=y['probability'].argmax(-1)
                    top=mu.gather(2,pick[...,None,None,None].expand(-1,-1,1,80,2)).squeeze(2)
                    result[start:start+n,gate]=top;choices[start:start+n,gate]=pick
            finally:self.model.context.forward=original
        result=result.cpu().numpy();choices=choices.cpu().tolist()
        if self.verify and self.calls<5:
            reference,reference_choices=super().predict(f,plans,ctx,target_ids)
            self.reference_result=reference
            error=float(np.max(np.abs(reference-result),initial=0))
            agree=reference_choices==choices
            self.agreement.append({'call':self.calls,'max_position_difference_m':error,'same_top1_modes':agree})
            np.testing.assert_allclose(reference,result,rtol=2e-5,atol=2e-4)
            assert agree,'Batching changed per-agent mode selections'
        else:self.reference_result=None
        self.calls+=1
        return result,choices
