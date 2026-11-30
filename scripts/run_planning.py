import argparse,json,os,sys,subprocess,hashlib,concurrent.futures,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def main():
 a=argparse.ArgumentParser();a.add_argument('--planner',choices=['rtv','rtvg','centerline4_experimental'],required=True);a.add_argument('--benchmark',choices=['interplan80','test14hard_reactive'],required=True);a.add_argument('--db-root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--gpus',default='0,1');a.add_argument('--limit',type=int);a.add_argument('--token');a.add_argument('--dry-run',action='store_true');args=a.parse_args()
 if args.planner=='centerline4_experimental' and args.benchmark!='test14hard_reactive':a.error('This experimental version was only evaluated on Test14-hard reactive.')
 required=['NDPNET_ROOT','NDPNET_CHECKPOINT','M2I_ROOT','M2I_CHECKPOINT','NUPLAN_DEVKIT_ROOT','INTERPLAN_ROOT','NUPLAN_MAPS_ROOT']
 missing=[k for k in required if not os.environ.get(k)]
 if missing:a.error('Set environment variables: '+', '.join(missing))
 rows=json.loads((R/'configs'/(args.benchmark+'_manifest.json')).read_text())
 if args.token:rows=[r for r in rows if r['token']==args.token]
 if args.limit:rows=rows[:args.limit]
 if not rows:a.error('No matching scenarios')
 gpus=args.gpus.split(',');out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 # Lock the output directory across all workers/processes; never mix configurations.
 import fcntl
 lock=(out/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 protocol={'planner':args.planner,'benchmark':args.benchmark,'seed':3407,'manifest_sha256':hashlib.sha256((R/'configs'/(args.benchmark+'_manifest.json')).read_bytes()).hexdigest(),'source_sha256':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['planners','runtime','src','third_party'] for p in (R/folder).rglob('*.py')},'weights':{k:hashlib.sha256(Path(os.environ[k]).read_bytes()).hexdigest() for k in ['NDPNET_CHECKPOINT','M2I_CHECKPOINT']}}
 erd=Path(os.environ.get('ERD6_CHECKPOINT',R/'checkpoints/erd6/conditional_best.pt'));protocol['weights']['ERD6']=hashlib.sha256(erd.read_bytes()).hexdigest()
 signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
 if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol,'Output contains a different protocol'
 else:(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
 def worker(slot):
  for row in rows[slot::len(gpus)]:
   d=out/row['token'];d.mkdir(exist_ok=True)
   if (d/'complete.json').exists():assert json.loads((d/'complete.json').read_text())['signature']==signature;continue
   db=list(args.db_root.rglob(row['log_name']+'.db'));assert len(db)==1,(row['log_name'],db)
   env=dict(os.environ,RAD_OUTPUT=str(d),AB_ARM='RTV',BENCHMARK=args.benchmark,CUDA_VISIBLE_DEVICES=gpus[slot],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',HYDRA_FULL_ERROR='1',NUPLAN_EXP_ROOT=str(out),NUPLAN_DATA_ROOT=str(args.db_root))
   cmd=[sys.executable,str(R/'planners'/args.planner/'run.py'),'planner=pdm_conditional','worker=sequential','scenario_builder.max_workers=1','scenario_builder.db_files='+json.dumps([str(db[0])]),'scenario_filter.scenario_tokens='+json.dumps([row['token']]),'output_dir='+str(d),'enable_simulation_progress_bar=false','verbose=false','seed=3407','~main_callback.metric_summary_callback']
   search=[f'file://{R / "configs/hydra"}','pkg://interplan.planning.script.config.common','pkg://interplan.planning.script.config.simulation','pkg://interplan.planning.script.experiments','pkg://nuplan.planning.script.config.common','pkg://nuplan.planning.script.config.simulation','pkg://nuplan.planning.script.experiments']
   cmd+=['hydra.searchpath=['+','.join(search)+']']
   if args.benchmark=='interplan80':cmd+=['+simulation=default_interplan_benchmark','scenario_filter=interplan10','experiment_name=RTV_ENDPNet_8s']
   else:cmd+=['+simulation=closed_loop_reactive_agents','scenario_builder=nuplan_challenge','scenario_filter=test14-hard','scenario_filter.log_names=null','scenario_filter.num_scenarios_per_type=null','metric_dir=metrics/closed_loop_reactive_agents']
   (d/'command.json').write_text(json.dumps(cmd,indent=2))
   if args.dry_run:print(' '.join(cmd),flush=True);continue
   try:
    with (d/'console.log').open('a') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    import pandas as pd
    rr=pd.read_parquet(d/'runner_report.parquet');assert len(rr)==1 and rr.succeeded.all(),'Simulation failed; inspect console.log'
    assert list((d/'aggregator_metric').glob('*.parquet'))
    (d/'complete.json').write_text(json.dumps({'signature':signature,'token':row['token'],'ended':time.time()}))
   except Exception as e:(d/'error.json').write_text(json.dumps({'error':repr(e),'time':time.time()}));print(row['token'],repr(e),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:list(ex.map(worker,range(len(gpus))))
if __name__=='__main__':main()
