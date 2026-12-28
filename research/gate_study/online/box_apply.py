"""Isolated prefix intervention, with identical computation in control."""
import numpy as np
import torch
from joint_fast import Predictor
from interaction_k12.frames import to_local
from box_geometry import risks

class PairedBox:
    def __init__(self,primary):
        self.model=Predictor(3.,.08)
        self.model.net=primary

    @torch.inference_mode()
    def evaluate(self,x,current,plan,top,sizes,ego_size):
        y,p=self.model(x,current,plan[:,:,:2].contiguous())
        highest=y.gather(2,p.argmax(-1)[:,:,None,None,None].expand(-1,-1,1,80,2)).squeeze(2)
        torch.testing.assert_close(highest,top,atol=5e-5,rtol=1e-4)
        local=to_local(plan[:,None,:,:2],x['origin'][None,:,None],x['yaw'][None,:,None])
        yaw=plan[:,None,:,2]-x['yaw'][None,:,None]
        ego=torch.cat([local,yaw[...,None]],-1)
        return risks(ego,y,p,sizes,ego_size)['box'].cpu().numpy()

    def compare(self,planner,plan,ids,objects,vp,scores,apply):
        f=planner.forecast
        sizes=torch.tensor([[objects[u].box.length,objects[u].box.width] for u in ids],device='cuda',dtype=torch.float32)
        bank=torch.tensor(plan[planner.take],device='cuda',dtype=torch.float32)
        assert np.array_equal(plan[planner.take][planner.inverse],plan)
        risk=self.evaluate(*f.box_inputs[:2],bank,f.box_inputs[2],sizes,(vp.length,vp.width))[planner.inverse]
        assert np.isfinite(risk).all()
        adjusted=scores*(1-risk@np.array([.05,.025]))
        assert np.array_equal(scores>0,adjusted>0)
        base=planner.choose(scores.copy())
        pick=planner.choose(adjusted)
        diff=float(np.linalg.norm(plan[base,:50,:2]-plan[pick,:50,:2],axis=-1).max())
        report=dict(before=base,after=pick,base_risk=risk[base].tolist(),new_risk=risk[pick].tolist(),
                    d5=diff,advantage=float(adjusted[pick]-adjusted[base]),applied=apply)
        return (adjusted if apply else scores),report
