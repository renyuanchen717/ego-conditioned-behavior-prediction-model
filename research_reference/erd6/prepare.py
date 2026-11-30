import os,sys,json,time,hashlib,struct,collections,concurrent.futures,traceback
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'
import numpy as np,torch
torch.set_num_threads(1)
R=Path('/mnt/d/nuPlan/ERD6');DATA=Path('/mnt/d/nuPlan/WOMD_interhub_m2i');CACHE=Path('/mnt/d/nuPlan/InteractionK12_direct/D_m2i/cache')
sys.path.insert(0,str(DATA));from relations import relation
sys.path.insert(0,'/mnt/d/nuPlan/NDPNet_adapter/optional_womd_deps')
from waymo_open_dataset.protos.scenario_pb2 import Scenario
HASH='c437f3148045b6391a030104bf16005e2d41bee2bb208382fe44fed62413335a'
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def work(task):
 sid,split,items,path=task
 out=R/'labels'/f'{split}_{sid}.pt';done=out.with_suffix('.json')
 if done.exists():return json.loads(done.read_text())
 with open(path,'rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];f.read(4);raw=f.read(n)
 s=Scenario();s.ParseFromString(raw);assert s.scenario_id==sid and s.current_time_index==10
 assert len(s.timestamps_seconds)==91 and np.allclose(np.diff(s.timestamps_seconds),.1,atol=.005)
 ids=[str(t.id) for t in s.tracks];lookup={u:i for i,u in enumerate(ids)}
 pos=np.array([[[v.center_x,v.center_y] for v in t.states] for t in s.tracks],np.float64)
 vel=np.array([[[v.velocity_x,v.velocity_y] for v in t.states] for t in s.tracks],np.float32)
 yaw=np.array([[v.heading for v in t.states] for t in s.tracks],np.float32)
 valid=np.array([[v.valid for v in t.states] for t in s.tracks],bool)
 labels=dict(agent_ids=ids,position=torch.from_numpy(pos),velocity=torch.from_numpy(vel),heading=torch.from_numpy(yaw),valid=torch.from_numpy(valid),timestamps=torch.tensor(s.timestamps_seconds,dtype=torch.float64),source_sha256=hashlib.sha256(raw).hexdigest())
 checked=[]
 for row in items:
  x=torch.load(row['path'],map_location='cpu',weights_only=True)
  assert x['backbone_hash']==HASH and str(x['conditioning_id'])==row['conditioning_id']
  assert x['ego_plan_valid_mask'].all()
  ai=[lookup[str(u)] for u in x['agent_ids']]
  assert torch.isfinite(x['agent_features']).all() and torch.isfinite(x['native']).all()
  rel=pos[ai,11:]-pos[ai,10:11]
  y=yaw[ai,10];co=np.cos(y);si=np.sin(y);rot=np.stack([co,-si,si,co],-1).reshape(-1,2,2)
  gt=np.einsum('ati,aij->atj',rel,rot)
  mask=x['future_valid'].numpy()
  assert np.all(~mask|valid[ai,11:])
  if mask.any():assert np.max(abs(gt[mask]-x['gt'].numpy()[mask]))<.03
  assert np.max(abs(np.arctan2(np.sin(y-x['yaw'].numpy()),np.cos(y-x['yaw'].numpy()))))<.001
  ego=lookup[row['conditioning_id']]
  if split=='val':
   def array(i):return np.array([[pos[i,k,0],pos[i,k,1],yaw[i,k],s.tracks[i].states[k].length,s.tracks[i].states[k].width,k-10] for k in range(11,91) if valid[i,k]],float).reshape(-1,6)
   ea=array(ego);reactors=[]
   for i in ai:
    if i==ego:continue
    if relation(ea,array(i))['relation']=='a_to_b':reactors.append(ids[i])
   row=dict(row,reactor_ids=reactors)
  maskr=torch.tensor([str(u) in row['reactor_ids'] for u in x['agent_ids']])&x['target_mask']&x['current_valid']&x['future_valid'].any(-1)
  absent=sorted(set(row['reactor_ids'])-set(map(str,x['agent_ids'])))
  checked.append(dict(row,labels_path=str(out),effective_reactors=int(maskr.sum()),missing_context_reactors=absent))
 t=out.with_suffix('.tmp');torch.save(labels,t);t.replace(out)
 result=dict(scene=sid,split=split,rows=checked);save(done,result);return result
def main():
 train=rows(DATA/'train.jsonl');tc={r['branch_id']:r for r in rows(CACHE/'train.jsonl')}
 vc=rows(CACHE/'val.jsonl');vraw={r['sample_id']:r for r in rows(DATA/'val_native.jsonl')}
 selected=[r for r in train if r['annotated_reactor_ids'] and r['regular_10hz'] and r['complete_conditioning_future']]
 assert len(selected)==59307 and len(vc)==7776
 tasks=collections.defaultdict(list);native={}
 for r in selected:
  cache=tc[r['sample_id']];sid=r['root_scene_id'];native[('train',sid)]=str(DATA/'scenes'/sid/'original.tfrecord')
  tasks[('train',sid)].append(dict(cache,sample_id=r['sample_id'],root_scene_id=sid,conditioning_id=r['conditioning_id'],reactor_ids=r['annotated_reactor_ids'],augmentation=r['augmentation']))
 for r in vc:
  raw=vraw[r['scene_id']];sid=r['scene_id'];native[('val',sid)]=raw['path']
  tasks[('val',sid)].append(dict(r,sample_id=sid,root_scene_id=sid,conditioning_id=raw['conditioning_id'],reactor_ids=[],augmentation='none'))
 tr={s for (k,s) in tasks if k=='train'};va={s for (k,s) in tasks if k=='val'};assert not tr&va
 assert not {r['split_group_id'] for k,v in tasks.items() if k[0]=='train' for r in v}&{r['split_group_id'] for k,v in tasks.items() if k[0]=='val' for r in v}
 hashes={str(p):sha(p) for p in [DATA/'train.jsonl',DATA/'val_native.jsonl',CACHE/'train.jsonl',CACHE/'val.jsonl']}
 save(R/'preflight.json',dict(train_samples=len(selected),val_samples=len(vc),scene_overlap=0,group_overlap=0,manifest_hashes=hashes))
 result={'train':[],'val':[]};start=time.time()
 jobs=[(sid,k,v,native[(k,sid)]) for (k,sid),v in tasks.items()]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
  futures={ex.submit(work,t):t[0] for t in jobs}
  for i,f in enumerate(concurrent.futures.as_completed(futures),1):
   d=f.result();result[d['split']]+=d['rows']
   if i%20==0 or i==len(jobs):
    save(R/'preprocessing_progress.json',dict(phase='auditing_cached_features_and_native_labels',scenes_done=i,scenes_total=len(jobs),train_checked=len(result['train']),val_checked=len(result['val']),elapsed_s=time.time()-start,updated=time.time()))
 for split in result:
  result[split].sort(key=lambda r:r['sample_id'])
  (R/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result[split]))
  (R/f'{split}_zero_reactor_samples.json').write_text(json.dumps([r['sample_id'] for r in result[split] if not r['effective_reactors']],indent=2))
 assert (len(result['train']),len(result['val']))==(59307,7776)
 # Retain every sample, including any whose annotated target is excluded by original target eligibility.
 save(R/'data_audit.json',dict(passed=True,train_samples=59307,val_samples=7776,train_reactor_targets=sum(r['effective_reactors'] for r in result['train']),val_reactor_targets=sum(r['effective_reactors'] for r in result['val']),train_zero_reactor_samples=sum(not r['effective_reactors'] for r in result['train']),val_zero_reactor_samples=sum(not r['effective_reactors'] for r in result['val']),scene_overlap=0,original_cache_unchanged=True,labels_method='existing M2I-style train labels; same geometry rule for validation, not official learned M2I predictor',manifest_hashes=hashes))
 save(R/'preprocessing_progress.json',dict(phase='complete',train_checked=59307,val_checked=7776,elapsed_s=time.time()-start,updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:save(R/'preprocessing_error.json',dict(traceback=traceback.format_exc(),time=time.time()));raise
