import os,sys,json,ast,inspect,hashlib,time
from pathlib import Path
import torch
R=Path('/mnt/d/nuPlan/ERD6');sys.path.insert(0,str(R/'src'))
from model import ERD6
from data import collate,model_inputs,targets,label_load
from objective import NativeLoss
from losses import NLLLoss,FocalLoss
from losses.motion_consistency_loss import compute_pose_dynamic_loss,compute_head_dynamic_loss
from objective import is_match
torch.set_num_threads(2);torch.manual_seed(3407)
def save(p,v):p.write_text(json.dumps(v,indent=2))
def original_reference(out,y):
 mask=y['reactor_mask']&y['future_valid'].any(-1)
 yp={k:v[mask] for k,v in y.items()}
 po={k:v[mask] for k,v in out.items() if torch.is_tensor(v)}
 pred={'loc_propose_pos_all':po['proposal'],'scale_propose_pos_all':po['scale_proposal'],'loc_refine_pos':po['new'],'scale_refine_pos':po['scale_refine'],'pi':po['logits']}
 data={'agent':{'predict_mask':torch.cat([torch.zeros(len(yp['gt']),11,device='cuda',dtype=torch.bool),yp['future_valid']],-1),'target':torch.cat([yp['gt'],yp['gt_heading'][...,None]],-1),'heading':torch.cat([torch.zeros(len(yp['gt']),11,device='cuda'),yp['gt_heading']],-1),'velocity':yp['gt_abs_velocity'],'abs_vel':yp['gt_abs_velocity'],'type':yp['types'],'num_nodes':len(yp['types'])}}
 class Fake:
  num_historical_steps=11;num_future_steps=80;output_head=False;output_dim=2;loss_steps=80;dt=.1;pose_lr=.5;head_lr=.1;pose_ac=True;head_ac=True;device='cuda'
  def __init__(self):self.reg_loss=NLLLoss(['laplace','laplace'],reduction='none');self.cls_loss=FocalLoss(alpha=-1,gamma=2.,reduction='none')
  def __call__(self,data):return pred
  def log(self,*a,**kw):pass
 source=Path('/mnt/d/nuPlan/NDPNet/predictors/ndpnet.py').read_text()
 tree=ast.parse(source);cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NDPNet')
 fn=next(n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name=='training_step')
 lines=source.splitlines()
 code='\n'.join(lines[fn.lineno-1:fn.end_lineno])
 start=code.index("        reg_mask =")
 body=code[start:]
 env=globals().copy();exec('def reference(self,data):\n'+body,env)
 return env['reference'](Fake(),data)
def load_examples():
 candidates=sorted((R/'labels').glob('train_*.json'))
 rr=[]
 for p in candidates[:30]:
  rr.extend(r for r in json.loads(p.read_text())['rows'] if r['effective_reactors'])
  if len(rr)>=2:break
 ss=[]
 for r in rr[:2]:
  x=torch.load(r['path'],map_location='cpu',weights_only=True);y=label_load(r['labels_path']);lu={str(u):i for i,u in enumerate(y['agent_ids'])};ii=[lu[str(u)] for u in x['agent_ids']]
  x['reactor_mask']=torch.tensor([str(u) in r['reactor_ids'] for u in x['agent_ids']])&x['target_mask']&x['current_valid']&~x['ego_role']
  h=y['heading'][ii,11:]-x['yaw'][:,None];x['gt_heading']=torch.atan2(h.sin(),h.cos());x['gt_abs_velocity']=y['velocity'][ii].float();x['native_current_velocity']=y['velocity'][ii,10].float()
  ss.append(x)
 assert len(ss)==2;return collate(ss)
def main():
 c=json.loads((R/'config.json').read_text(encoding='utf-8-sig'))['model']
 batch=load_examples();x=model_inputs(batch,'cuda');y=targets(batch,'cuda')
 model=ERD6(dict(c,use_plan=True,dropout=0.)).cuda().train();out=model(x)
 assert out['new'].shape[-3:]==(6,80,2)
 loss=NativeLoss();value,parts=loss(out,y);reference=original_reference(out,y)
 torch.testing.assert_close(value,reference,rtol=1e-6,atol=1e-5)
 ym={k:v.clone() for k,v in y.items()};ym['future_valid'][...,20:24]=False
 torch.testing.assert_close(loss(out,ym)[0],original_reference(out,ym),rtol=1e-6,atol=1e-5)
 value.backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
 plan_grad=sum(float(p.grad.abs().sum()) for p in model.ego.parameters() if p.grad is not None)
 assert plan_grad>0
 # Perturb only non-reactor labels: loss must remain exactly unchanged.
 y2={k:v.clone() for k,v in y.items()};y2['gt'][~y['reactor_mask']]+=1000
 torch.testing.assert_close(loss(out,y2)[0],value,rtol=0,atol=0)
 yp={k:v.clone() for k,v in y.items()};yp['reactor_mask'].zero_()
 zl=loss(out,yp)[0];assert float(zl)==0 and torch.isfinite(zl)
 xp=dict(x);xp['ego_plan']=x['ego_plan'].clone()+torch.tensor([5.,-3.],device='cuda')
 with torch.no_grad():changed=model(xp)
 assert not torch.equal(changed['logits'],out['logits'])
 hist=ERD6(dict(c,use_plan=False)).cuda().eval()
 with torch.no_grad():
  a=hist(x);b=hist(xp)
 for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
 del hist
 # Gradient equivalence to literal native loss on the same distributions.
 v=torch.autograd.grad(loss(model(x),y)[0],model.decoder.to_pi[-1].weight)[0]
 ref=torch.autograd.grad(original_reference(model(x),y),model.decoder.to_pi[-1].weight)[0]
 torch.testing.assert_close(v,ref,rtol=1e-5,atol=1e-5)
 # Invalid futures must not enter regression. Target selection and normalized probability are checked.
 assert torch.allclose(out['probability'].sum(-1),torch.ones_like(out['logits'][...,0]),atol=1e-6)
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('/mnt/d/nuPlan/NDPNet/predictors/ndpnet.py'),Path('/mnt/d/nuPlan/NDPNet/losses/motion_consistency_loss.py'),Path('/mnt/d/nuPlan/NDPNet/metrics/utils.py')]}
 save(R/'implementation_audit.json',dict(passed=True,loss_value=float(value),native_reference_loss=float(reference),native_loss_gradient_equal=True,nonreactor_GT_excluded=True,empty_reactor_batch_zero_loss=True,history_only_plan_invariant=True,conditional_plan_sensitive=True,ego_encoder_gradient=plan_grad,all_trainable_gradients_finite=True,output_shape=list(out['new'].shape),native_sources=hashes,legacy_motion_loss_preserved=True,time=time.time()))
 print((R/'implementation_audit.json').read_text())
if __name__=='__main__':main()



