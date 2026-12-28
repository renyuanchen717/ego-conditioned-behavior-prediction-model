"""Fixed shape CUDA graph, reusable across scenes with the same ordered type vector."""
import torch
from joint_fast import Predictor
from vru_infer import Routed

class Replay:
    @torch.inference_mode()
    def __init__(self,x,current,plans,types):
        assert plans.is_cuda and len(plans)>0 and len(types)>0
        assert torch.equal(types.cpu(),x['types'].cpu())
        self.types=types.cpu().clone()
        self.net=Predictor(3.,.08)
        self.net.net=Routed()
        self.net.net.prepare(self.types)
        self.x={k:v.clone() for k,v in x.items()}
        self.current=current.clone()
        self.plans=plans.clone()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.net(self.x,self.current,self.plans)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.output=self.net(self.x,self.current,self.plans)
    @torch.inference_mode()
    def __call__(self,x,current,plans,types):
        # CPU metadata supplied by caller must match actual target order.
        if types.is_cuda or not torch.equal(types,self.types):raise ValueError('Rebuild for changed target types')
        for dst,src in [(self.current,current),(self.plans,plans)]+[(v,x[k]) for k,v in self.x.items()]:
            if dst.shape!=src.shape or dst.dtype!=src.dtype or dst.device!=src.device:raise ValueError('Input layout changed')
            dst.copy_(src)
        self.graph.replay()
        return tuple(z.clone() for z in self.output)
