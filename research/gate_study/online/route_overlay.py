"""Overlay on the frozen compact predictor. Only the routing policy changes."""
import json, os
from pathlib import Path
import torch
from compact_base import BatchedForecast as Base
from local_router import LocalRouter

class BatchedForecast(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.path.joinpath('relations.json').rename(self.path/'prediction_weights.json')
        self.router=LocalRouter(os.environ['M2I_CHECKPOINT'],False,True,True,True)

    def prepare(self,f,ctx,target_ids,api,ego,origin):
        result=self.router.predict(ctx,target_ids,api,ego,origin)
        self.gate=torch.as_tensor(result['ego_influencer'],dtype=torch.bool).cpu()
        self.last={'reactors':[uid for uid,on in zip(target_ids,self.gate.tolist()) if on]}

    @torch.inference_mode()
    def predict(self,f,plans,ctx,target_ids):
        y,choices=super().predict(f,plans,ctx,target_ids)
        idx=torch.tensor([f['metadata']['track_ids'].index(u) for u in target_ids])
        native=f['mu'].cpu()[idx]
        best=f['log_w'].cpu()[idx].argmax(-1)
        off=~self.gate
        assert off.shape==(len(target_ids),) and y.shape[1]==len(off)
        y[:,off.numpy()]=native[off,best[off]].numpy()
        choices[:,off.numpy()]=best[off].numpy()
        return y,choices
