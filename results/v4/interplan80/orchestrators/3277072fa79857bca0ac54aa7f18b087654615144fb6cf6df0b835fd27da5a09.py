"""Immutable-config experiment runner; validates completion instead of process exit alone."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time,shutil
from pathlib import Path
R=Path(os.environ.get('RESEARCH_REPO',Path(__file__).resolve().parents[1]))
def main():
 os.environ.setdefault('ERD6_CHECKPOINT',str(R/'checkpoints/erd6/conditional_best.pt'))
 p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--benchmark',choices=['dev','interplan_dev','test14hard_reactive','interplan80'],default='dev');p.add_argument('--workers',type=int,default=1);p.add_argument('--seed',type=int,default=3407);p.add_argument('--limit',type=int);p.add_argument('--timeout',type=int,default=3600);p.add_argument('--gpu-slots',type=int,default=4);p.add_argument('--resume-frozen',action='store_true');p.add_argument('--allocator',default=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'));p.add_argument('--code-source',type=Path,default=R/'research');a=p.parse_args()
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 import fcntl
 lock=(out/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rows=json.loads(a.manifest.read_text());rows=rows[:a.limit] if a.limit else rows
 config=json.loads(a.config.read_text());code_source=a.code_source.resolve()
 assert not (out/'code').is_relative_to(code_source), 'Output code cannot be nested within source'
 protocol=dict(config=config,manifest=str(a.manifest.resolve()),rows=rows,benchmark=a.benchmark,seed=a.seed,source={str(Path(folder)/f.relative_to(code_source if folder=='research' else R/folder)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ['research','runtime','src','planners/rtvg','third_party'] for f in (code_source if folder=='research' else R/folder).rglob('*.py')},weights={key:hashlib.sha256(Path(os.environ[key]).read_bytes()).hexdigest() for key in ['NDPNET_CHECKPOINT','M2I_CHECKPOINT','ERD6_CHECKPOINT']})
 protocol['allocator']=a.allocator
 protocol['external_sources']={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ['external/NDPNet','external/M2I','external/nuplan-devkit','external/interPlan'] for f in (R/folder).rglob('*') if f.is_file() and f.suffix in ('.py','.yaml','.yml','.so')}
 protocol['configuration_files']={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ['configs','planners/rtvg'] for f in (R/folder).rglob('*.yaml')}
 selection_file=a.config.parent/'selection.json'
 if selection_file.exists():
  selection=json.loads(selection_file.read_text())
  assert selection['config']==config and selection.get('allocator','')==(a.allocator or '') and selection['seed']==a.seed,'Frozen configuration/allocator/seed mismatch'
  for key,digest in selection['source'].items():assert protocol['source']['research/'+key]==digest,('Frozen source mismatch',key)
  identity=selection['runtime_identity']
  for key in ['weights','configuration_files','external_sources']:assert protocol[key]==identity[key],('Frozen runtime mismatch',key)
  assert {k:v for k,v in protocol['source'].items() if not k.startswith('research/')}==identity['nonresearch_source'],'Frozen nonresearch source mismatch'
 pp=out/'protocol.json'
 if pp.exists():
  previous=json.loads(pp.read_text())
  if a.resume_frozen:
   for field in ['config','rows','benchmark','seed','weights','configuration_files']:assert previous[field]==protocol[field],f'Changed {field}'
   if 'allocator' in previous:assert previous['allocator']==protocol['allocator'],'Allocator changed'
   if 'external_sources' in previous:assert previous['external_sources']==protocol['external_sources'],'External source changed'
   for name,digest in previous['source'].items():
    file=out/'code'/Path(name).relative_to('research') if name.startswith('research/') else R/name
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest,f'Frozen source changed: {name}'
   protocol=previous
  else:assert previous==protocol,'Configuration/source differs; use a new output directory or --resume-frozen'

 else:pp.write_text(json.dumps(protocol,indent=2))
 (out/'config.json').write_text(json.dumps(config,indent=2))
 if not (out/'code').exists():shutil.copytree(code_source,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
 invocation=dict(timestamp_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),argv=sys.argv,workers=a.workers,gpu_slots=a.gpu_slots,timeout_s=a.timeout,allocator=a.allocator,orchestrator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 with (out/'invocations.jsonl').open('a') as invocation_file:invocation_file.write(json.dumps(invocation)+'\n')
 orchestrators=out/'orchestrators';orchestrators.mkdir(exist_ok=True)
 (orchestrators/(invocation['orchestrator_sha256']+'.py')).write_bytes(Path(__file__).read_bytes())
 dbroot=Path(os.environ['NUPLAN_DB_ROOT']).resolve()
 def worker(row):
  dest=out/row['token']
  if (dest/'complete.json').exists():return
  if dest.exists() and any(dest.iterdir()):
   archive=out/'attempts';archive.mkdir(exist_ok=True)
   shutil.move(str(dest),str(archive/(row['token']+'_'+str(time.time_ns()))))
  dest.mkdir(exist_ok=True)
  env=dict(os.environ,RAD_OUTPUT=str(dest),BENCHMARK=a.benchmark,RESEARCH_CONFIG=str(out/'config.json'),RESEARCH_REPO=str(R),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',HYDRA_FULL_ERROR='1',NUPLAN_EXP_ROOT=str(out))
  if a.allocator:env['PYTORCH_CUDA_ALLOC_CONF']=a.allocator
  for key in ['RESEARCH_SCENARIO_SPEC','RESEARCH_EXPECTED_EGO_XY','RESEARCH_EXPECTED_START_US','RESEARCH_EXPECTED_OBSTACLE','RESEARCH_EXPECTED_OBSTACLES']:env.pop(key,None)
  if row.get('synthetic_development'):
   assert a.benchmark=='interplan_dev'
   specification=dest/'scenario_specification.json';specification.write_text(json.dumps({row['base_token']:row['modification_details']},indent=2))
   env['RESEARCH_SCENARIO_SPEC']=str(specification)
   if 'initial_ego_xy' in row:
    env['RESEARCH_EXPECTED_EGO_XY']=json.dumps(row['initial_ego_xy'])
    env['RESEARCH_EXPECTED_START_US']=str(row['placement_start_time_us'])
    detail=row['modification_details']['special_scenario'][row['token'].split('-s')[-1]]
    env['RESEARCH_EXPECTED_OBSTACLE']=json.dumps(detail.get('stopped_vehicle',detail.get('cones'))[0])
    env['RESEARCH_EXPECTED_OBSTACLES']=json.dumps(detail.get('stopped_vehicle',detail.get('cones')))
  db=dbroot/(row['log_name']+'.db');assert db.exists()
  cmd=[sys.executable,str(out/'code/run.py'),'planner=research','worker=sequential','scenario_builder.max_workers=1','scenario_builder.db_files='+json.dumps([str(db)]),'scenario_filter.scenario_tokens='+json.dumps([row['token']]),'output_dir='+str(dest),'enable_simulation_progress_bar=false','verbose=false','seed='+str(a.seed),'~main_callback.metric_summary_callback']
  search=[f'file://{R/"configs/hydra"}','pkg://interplan.planning.script.config.common','pkg://interplan.planning.script.config.simulation','pkg://interplan.planning.script.experiments','pkg://nuplan.planning.script.config.common','pkg://nuplan.planning.script.config.simulation','pkg://nuplan.planning.script.experiments']
  cmd+=['hydra.searchpath=['+','.join(search)+']']
  if a.benchmark.startswith('interplan'):
   cmd+=['+simulation=default_interplan_benchmark','scenario_filter='+('interplan10' if a.benchmark=='interplan80' else 'benchmark_scenarios'),'experiment_name=research']
   if a.benchmark=='interplan_dev':cmd+=['scenario_filter.log_names=null']
  else:cmd+=['+simulation=closed_loop_reactive_agents','scenario_builder=nuplan_challenge','scenario_filter=test14-hard','scenario_filter.log_names=null','scenario_filter.num_scenarios_per_type=null','metric_dir=metrics/closed_loop_reactive_agents']
  (dest/'command.json').write_text(json.dumps(cmd,indent=2))
  began=time.time();slot=None
  if config['prediction'] not in ('cv','official'):
   locks=R/'outputs/research/gpu_slots';locks.mkdir(parents=True,exist_ok=True)
   while slot is None:
    for index in range(a.gpu_slots):
     candidate=(locks/str(index)).open('w')
     try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:candidate.close();continue
     # Leave headroom for a full candidate batch, including unmanaged older runs.
     free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
     if free<30000:candidate.close();break
     slot=candidate;break
    if slot is None:time.sleep(5)
  began=time.time()
  try:
   with (dest/'console.log').open('a') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout,check=True)
   import pandas as pd
   report=pd.read_parquet(dest/'runner_report.parquet')
   assert len(report)==1 and report.succeeded.all(),'Simulation failed'
   assert list((dest/'aggregator_metric').glob('*.parquet')),'Missing aggregate metrics'
   (dest/'complete.json').write_text(json.dumps(dict(elapsed_s=time.time()-began,token=row['token'])))
   if (dest/'error.json').exists():(dest/'error.json').rename(dest/('previous_error_'+str(int(time.time()))+'.json'))
   print('COMPLETE',row['token'],round(time.time()-began),flush=True)
  except Exception as exc:
   (dest/'error.json').write_text(json.dumps(dict(error=repr(exc),elapsed_s=time.time()-began)))
   print('FAILED',row['token'],repr(exc),flush=True)
  finally:
   if slot is not None:slot.close()
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(worker,rows))
 failures=[r['token'] for r in rows if not (out/r['token']/'complete.json').exists()]
 (out/'coverage.json').write_text(json.dumps(dict(expected=len(rows),completed=len(rows)-len(failures),failed=failures),indent=2))
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
