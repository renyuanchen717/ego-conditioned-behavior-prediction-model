import os,sys,json,time,subprocess,hashlib,fcntl,threading,queue,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;OUT=BASE/'interplan80';OUT.mkdir(exist_ok=True)
a=argparse.ArgumentParser();a.add_argument('--smoke-only',action='store_true');args=a.parse_args()
lockfile=(OUT/'scheduler.lock').open('w');fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=Path('/mnt/d/nuPlan/FlowPlanner_C0_benchmark/interplan_baseline/manifest.json');rows=json.loads(manifest.read_text());assert len(rows)==80 and len({r['token'] for r in rows})==80
rows.sort(key=lambda r:(r['token']!='168c4e592f1b5984-s2',r['token']))
assert all(Path(r['db']).is_file() for r in rows)
source={p.name:digest(p) for p in ROOT.glob('*.py')}
protocol=dict(name='VE-hybrid',source_hashes=source,manifest_hash=digest(manifest),backend_sha256=digest(BASE/'source/python_planner/vec_qmdp_closed_planner.so'),upstream_commit='1bad54337e05f6e39c0227f7257b430d62ca3b38',benchmark='default_interplan_benchmark',total=80,tree_prior='Frozen NDPNet K6',conditional_prediction='M2I routed ERD6/native NDPNet K6',scoring='official crossScenarioEvaluationBatch, 21 points at 0.2s',candidate_horizon_seconds=8)
signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol,'Protocol changed'
else:save(OUT/'protocol.json',protocol)
save(OUT/'scenario_manifest.json',rows)
env=dict(os.environ)
env['INTERPLAN_ROOT']='/home/rc55937/DTPP_nuplan_finetuning/interPlan'
env.update(NUPLAN_MAPS_ROOT='/home/rc55937/BeTop_nuplan_finetuning/test14_native/maps',NUPLAN_DATA_ROOT='/mnt/d/nuPlan',NDPNET_ROOT='/mnt/d/nuPlan/NDPNet',NDPNET_CHECKPOINT='/mnt/d/nuPlan/NDPNet_evaluation/checkpoints/NDPNet.ckpt',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',HYDRA_FULL_ERROR='1',LD_LIBRARY_PATH=str(BASE/'build_env/lib')+':'+env.get('LD_LIBRARY_PATH',''))
env['PYTHONPATH']=':'.join([str(ROOT),'/home/rc55937/BeTop_nuplan_finetuning/nuplan-devkit','/home/rc55937/BeTop_nuplan_finetuning/deps','/mnt/d/nuPlan/FlowPlanner_C0_benchmark/deps','/mnt/d/nuPlan/FlowPlanner_C0_benchmark/interplan335_official/deps'])
state=dict(total=80,completed=0,active={},errors=[],phase='smoke');lk=threading.Lock()
for r in rows:
 d=OUT/'runs'/r['token']
 if (d/'complete.json').exists():
  assert json.loads((d/'complete.json').read_text())['signature']==signature
  state['completed']+=1

def update():state['updated']=time.time();save(OUT/'status.json',state)
def phase(items):
 jobs=queue.Queue()
 for r in items:
  if not (OUT/'runs'/r['token']/'complete.json').exists():jobs.put(r)
 def worker(slot):
  while True:
   try:r=jobs.get_nowait()
   except queue.Empty:return
   d=OUT/'runs'/r['token'];d.mkdir(parents=True,exist_ok=True)
   try:
    if (d/'console.log').exists():
     archive=OUT/'interrupted'/r['token']/str(time.time_ns());archive.mkdir(parents=True)
     for p in list(d.iterdir()):p.rename(archive/p.name)
    cmd=[sys.executable,str(ROOT/'run.py'),'+simulation=default_interplan_benchmark','planner=ve_hybrid','scenario_filter=interplan10','worker=sequential','scenario_builder.max_workers=1','scenario_builder.db_files='+json.dumps([r['db']]),'scenario_filter.scenario_tokens='+json.dumps([r['token']]),'output_dir='+str(d),'experiment_name=VE_hybrid_InterPlan80','enable_simulation_progress_bar=false','verbose=false','seed=3407','~main_callback.metric_summary_callback','hydra.searchpath=[pkg://interplan.planning.script.config.common,pkg://interplan.planning.script.config.simulation,pkg://interplan.planning.script.experiments,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.config.simulation,pkg://nuplan.planning.script.experiments]']
    save(d/'command.json',cmd)
    with (d/'console.log').open('a') as log:
     p=subprocess.Popen(cmd,env=dict(env,VE_OUTPUT=str(d),CUDA_VISIBLE_DEVICES=str(slot)),stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
     save(d/'worker.json',dict(pid=p.pid,started=time.time(),gpu=slot))
     with lk:state['active'][str(slot)]=dict(pid=p.pid,token=r['token'],gpu=slot);update()
     last=time.time()
     while p.poll() is None:
      time.sleep(3)
      try:last=max(last,(d/'heartbeat.json').stat().st_mtime,(d/'console.log').stat().st_mtime)
      except (FileNotFoundError,PermissionError):pass
      if time.time()-last>3600:
       p.terminate();p.wait(timeout=30);raise RuntimeError('No activity for 1 hour')
      with lk:update()
     assert p.returncode==0,f'Worker exit {p.returncode}'
    import pandas as pd
    rr=pd.read_parquet(d/'runner_report.parquet');assert len(rr)==1 and rr.succeeded.all()
    assert list((d/'aggregator_metric').glob('*.parquet'))
    save(d/'complete.json',dict(signature=signature,token=r['token'],ended=time.time()))
    with lk:state['completed']+=1
   except Exception as e:
    save(d/'error.json',dict(error=repr(e),traceback=__import__('traceback').format_exc(),time=time.time()))
    with lk:state['errors'].append(dict(token=r['token'],error=repr(e)))
    with jobs.mutex:jobs.queue.clear()
   finally:
    with lk:state['active'].pop(str(slot),None);update()
 with ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(worker,range(2)))
update();phase(rows[:2])
if not state['errors'] and not args.smoke_only:
 state['phase']='full';update();phase(rows[2:])
state['phase']='finished' if state['completed']==80 else 'smoke_passed' if not state['errors'] else 'blocked';update()
save(OUT/'launch_finished.json',state)
