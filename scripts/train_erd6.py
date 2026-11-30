import os,sys,json,time,math,random,collections,datetime,hashlib,traceback
from pathlib import Path
R=Path(os.environ['ERD6_DATA_ROOT'])

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,Subset
from erd6.data import Dataset,collate,targets,model_inputs
from erd6.model import ERD6
from erd6.objective import NativeLoss

from erd6.training_metrics import Stats,prediction_stats,digest
BACKBONE=Path(os.environ['NDPNET_CHECKPOINT'])
HASH='c437f3148045b6391a030104bf16005e2d41bee2bb208382fe44fed62413335a'
def save(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
class Batches:
 def __init__(self,rows,rank):self.rows=rows;self.rank=rank;self.epoch=0
 def __len__(self):return math.ceil(len(self.rows)/4)
 def __iter__(self):
  rng=random.Random(3407+self.epoch);groups=collections.defaultdict(list)
  for i,r in enumerate(self.rows):groups[r['root_scene_id']].append(i)
  for v in groups.values():rng.shuffle(v)
  order=[]
  while groups:
   keys=list(groups);rng.shuffle(keys)
   for k in keys:
    order.append(groups[k].pop())
    if not groups[k]:del groups[k]
  assert len(set(order))==len(self.rows)
  for j in range(0,len(order),4):
   ids=order[j:j+4];mid=(len(ids)+1)//2
   yield ids[:mid] if self.rank==0 else ids[mid:]
@torch.inference_mode()
def validate(models,loader,rank,epoch,root):
 for m in models.values():m.eval()
 stats=Stats(f'cuda:{rank}')
 seen=torch.zeros(1,device=f'cuda:{rank}',dtype=torch.long)
 for bi,batch in enumerate(loader):
  x=model_inputs(batch,f'cuda:{rank}');y=targets(batch,f'cuda:{rank}')
  gt=torch.where(y['future_valid'][...,None],y['gt'],0)
  scopes={'reactor':y['reactor_mask'],'other_targets':y['target_mask']&~y['reactor_mask'],'all_targets':y['target_mask']}
  for scope,mask in scopes.items():
   valid=y['future_valid']&mask[...,None]
   prediction_stats(stats,'frozen/'+scope,x['native'],x['native_prob'],gt,valid,x['types'])
  for name,m in models.items():
   out=m(x)
   prediction_stats(stats,name+'/reactor',out['new'],out['probability'],gt,y['future_valid']&y['reactor_mask'][...,None],x['types'])
   # Annotation routing is an OFFLINE DIAGNOSTIC, never a deployable learned router.
   gate=y['reactor_mask']
   pred=torch.where(gate[...,None,None,None],out['new'],x['native'])
   prob=torch.where(gate[...,None],out['probability'],x['native_prob'])
   assert torch.equal(pred[~gate],x['native'][~gate])
   prediction_stats(stats,name+'/annotation_gated_all',pred,prob,gt,y['future_valid']&y['target_mask'][...,None],x['types'])
  seen+=len(batch['scene_id'])
  if rank==0 and bi%25==0:save(root/'progress.json',dict(phase='validation',epoch=epoch,batches=bi+1,total_batches=len(loader),updated=time.time()))
 dist.all_reduce(seen);metrics=stats.finish()
 return dict(samples=int(seen),metrics=metrics,annotation_gated_is_diagnostic=True)
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(2)
 dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=90))
 smoke='--smoke' in sys.argv;root=R/('smoke' if smoke else 'runs');root.mkdir(exist_ok=True)
 if not smoke:
  assert json.loads((R/'data_audit.json').read_text())['passed']
  assert json.loads((R/'implementation_audit.json').read_text())['passed']
  assert json.loads((R/'smoke'/'result.json').read_text())['passed']
 train=Dataset('train');val=Dataset('val')
 assert (len(train),len(val))==(59307,7776)
 if smoke:
  original=train.rows;train.rows=original[:8];val.rows=original[:8]
 config=json.loads((R/'config.json').read_text(encoding='utf-8-sig'));models={};wrapped={};opts={};schedulers={}
 for name,use in [('conditional',True),('history_only',False)]:
  torch.manual_seed(3407)
  model=ERD6(dict(config['model'],use_plan=use)).to(rank)
  models[name]=model;wrapped[name]=DDP(model,device_ids=[rank],find_unused_parameters=False)
  opts[name]=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-4,weight_decay=.1)
  schedulers[name]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[name],T_max=30)
 batches=Batches(train.rows,rank)
 tl=DataLoader(train,batch_sampler=batches,num_workers=0 if smoke else 2,pin_memory=True,persistent_workers=not smoke,collate_fn=collate)
 vl=DataLoader(Subset(val,list(range(rank,len(val),2))),batch_size=1 if smoke else 2,num_workers=0 if smoke else 2,pin_memory=True,persistent_workers=not smoke,collate_fn=collate)
 loss_fn=NativeLoss();best={k:float('inf') for k in models};history=[];start=time.time();first=1
 identity=dict(backbone_hash=HASH,train_manifest_hash=digest(R/'train.jsonl'),validation_manifest_hash=digest(R/'val.jsonl'),config=config,code_hashes={p.name:digest(p) for p in (Path(__file__).parents[1]/'src/erd6').glob('*.py')},training_code_hash=digest(Path(__file__)))
 if not smoke and (root/'last.pt').exists():
  ck=torch.load(root/'last.pt',map_location=f'cuda:{rank}',weights_only=False);assert ck['identity']==identity
  for k in models:models[k].load_state_dict(ck['models'][k]);opts[k].load_state_dict(ck['optimizers'][k]);schedulers[k].load_state_dict(ck['schedulers'][k])
  first=ck['epoch']+1;best=ck['best'];history=json.loads((root/'history.json').read_text())
 for epoch in range(first,2 if smoke else 31):
  batches.epoch=epoch
  for m in wrapped.values():m.train()
  losses={k:0. for k in models}
  for step,batch in enumerate(tl,1):
   x=model_inputs(batch,f'cuda:{rank}');y=targets(batch,f'cuda:{rank}')
   assert not any(v.requires_grad for v in x.values() if torch.is_tensor(v))
   for name,m in wrapped.items():
    # Matched dropout seed and batches; the only ablation is removal of ego future.
    torch.manual_seed(3407+epoch*100000+step*2+rank)
    out=m(x);loss,parts=loss_fn(out,y,distributed=True)
    assert torch.isfinite(loss),parts
    opts[name].zero_grad(set_to_none=True);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(models[name].parameters(),2.)
    assert torch.isfinite(norm);opts[name].step();losses[name]+=float(loss.detach())
   if rank==0 and (step%20==0 or smoke):
    save(root/'progress.json',dict(phase='training',epoch=epoch,epochs=30,step=step,steps_per_epoch=len(tl),models=list(models),gpus=[0,1],average_local_losses={k:v/step for k,v in losses.items()},elapsed_s=time.time()-start,updated=time.time()))
  dist.barrier()
  report=validate(models,vl,rank,epoch,root)
  for v in schedulers.values():v.step()
  if rank==0:
   if smoke:
    save(root/'result.json',dict(passed=True,both_models_backward=True,both_gpus=True,**report))
   else:
    entry=dict(epoch=epoch,elapsed_s=time.time()-start,**report);history.append(entry);save(root/'history.json',history)
    for name in models:
     key=report['metrics']['micro/'+name+'/reactor/8s/minADE']['mean']
     assert key is not None
     if key<best[name]:
      best[name]=key
      torch.save(dict(model=models[name].state_dict(),epoch=epoch,identity=identity,variant=name,metrics=report),root/(name+'_best.tmp'))
      (root/(name+'_best.tmp')).replace(root/(name+'_best.pt'))
      save(root/(name+'_selected_validation.json'),entry)
    ck=dict(models={k:v.state_dict() for k,v in models.items()},optimizers={k:v.state_dict() for k,v in opts.items()},schedulers={k:v.state_dict() for k,v in schedulers.items()},epoch=epoch,best=best,identity=identity)
    torch.save(ck,root/'last.tmp');(root/'last.tmp').replace(root/'last.pt')
    save(root/'progress.json',dict(phase='epoch_complete',epoch=epoch,best=best,updated=time.time()))
    print(json.dumps(dict(epoch=epoch,best=best,reactor_metrics={k:v for k,v in report['metrics'].items() if k.startswith('micro/') and '/reactor/' in k})),flush=True)
  dist.barrier()
 if rank==0 and not smoke:
  assert digest(BACKBONE)==HASH
  save(root/'progress.json',dict(phase='complete',epochs=30,best=best,backbone_unchanged=True,updated=time.time()))
 dist.destroy_process_group()
if __name__=='__main__':
 try:main()
 except Exception:
  save(R/f'training_error_rank{os.environ.get("LOCAL_RANK","unknown")}.json',dict(error=traceback.format_exc(),time=time.time()));raise


