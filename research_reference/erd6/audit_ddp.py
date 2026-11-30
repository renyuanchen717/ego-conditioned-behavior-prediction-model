import os,sys,json,datetime
from pathlib import Path
R=Path('/mnt/d/nuPlan/ERD6');sys.path.insert(0,str(R));sys.path.insert(0,str(R/'src'))
import torch,torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from audit import load_examples
from data import model_inputs,targets
from model import ERD6
from objective import NativeLoss
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(2)
 dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=10));torch.manual_seed(12)
 # Uneven per-rank valid/reactor counts: verify global native loss gradient.
 b,a=3,3
 y=dict(gt=torch.randn(b,a,80,2,device=rank),gt_heading=torch.randn(b,a,80,device=rank)*.1,
        future_valid=torch.rand(b,a,80,device=rank)>.1,reactor_mask=torch.tensor([[1,0,1],[0,1,1],[1,0,0]],device=rank,dtype=torch.bool),
        types=torch.tensor([[1,2,1],[1,1,3],[2,1,1]],device=rank),gt_abs_velocity=torch.randn(b,a,91,2,device=rank),
        native_current_velocity=torch.randn(b,a,2,device=rank))
 p=torch.nn.Parameter(torch.tensor(.3,device=rank))
 base=torch.randn(b,a,6,80,2,device=rank);log=torch.randn(b,a,6,device=rank)
 def outputs():return dict(new=base*p,proposal=base*(p+.1),scale_refine=base.abs()+p.exp(),scale_proposal=base.abs()+p.exp()+.1,logits=log*p)
 fn=NativeLoss()
 full=fn(outputs(),y)[0];gfull=torch.autograd.grad(full,p)[0].clone()
 sl=slice(0,2) if rank==0 else slice(2,3)
 local=fn({k:v[sl] for k,v in outputs().items()},{k:v[sl] for k,v in y.items()},distributed=True)[0]
 g=torch.autograd.grad(local,p)[0];dist.all_reduce(g);g/=2
 torch.testing.assert_close(g,gfull,rtol=1e-5,atol=1e-5)
 c=json.loads((R/'config.json').read_text(encoding='utf-8-sig'))['model']
 batch=load_examples()
 # Each rank uses one real scene, keeping same padding but independent masks.
 xb={k:(v[rank:rank+1] if torch.is_tensor(v) else v[rank:rank+1]) for k,v in batch.items()}
 x=model_inputs(xb,rank);labels=targets(xb,rank)
 for name,use in [('conditional',True),('history_only',False)]:
  torch.manual_seed(3407);m=ERD6(dict(c,use_plan=use)).to(rank);ddp=DDP(m,device_ids=[rank])
  opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=2e-4)
  for step in range(2):
   out=ddp(x);loss,_=fn(out,labels,distributed=True)
   opt.zero_grad(set_to_none=True);loss.backward()
   assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
   opt.step()
  del m,ddp,opt
 if rank==0:
  (R/'ddp_audit.json').write_text(json.dumps(dict(passed=True,uneven_rank_native_loss_gradient_equal=True,conditional_two_steps=True,history_only_two_steps=True,both_gpus=True,global_reference_gradient=float(gfull),distributed_gradient=float(g)),indent=2))
 dist.destroy_process_group()
if __name__=='__main__':main()
