from pathlib import Path
import os,json,sys,subprocess,time,concurrent.futures,fcntl
root=Path(__file__).resolve().parent
repo=Path(os.environ['ECP_ROOT'])
work=Path(os.environ['VE_WORK'])
out=work/os.getenv('RUN','primary')
out.mkdir(exist_ok=True)
lock=(out/('full.lock' if 'remaining' in sys.argv else 'scheduler.lock')).open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
signature=None
if out.name=='primary':
    from protocol import verify
    signature=verify()
    assert not any(os.getenv(k) for k in ['PREFIX_STEPS','TOKENS','AUDIT','REPLAY_FIRST','INTERVENTION','PROFILE_BATCH'])
jobs=[]
for b,n in [('interplan80',80),('test14hard_reactive',272)]:
    rows=json.loads((repo/'results/ve_hybrid'/b/'scenario_manifest.json').read_text())
    assert len(rows)==len(set(r['token'] for r in rows))==n
    for r in rows[:1] if 'smoke' in sys.argv else (rows[1:] if 'remaining' in sys.argv else rows):
        if os.getenv('TOKENS') and r['token'] not in os.environ['TOKENS'].split(','):continue
        jobs.append((b,r))
def run(job):
    b,r=job
    token=r['token']
    d=out/b/token
    if (d/'complete.json').exists():
        m=json.loads((d/'complete.json').read_text())
        assert m['token']==token and m['signature']==signature
        return True
    if d.exists():
        archive=work/'attempts'/b/(token+'-'+str(time.time_ns()))
        archive.parent.mkdir(parents=True,exist_ok=True)
        d.rename(archive)
    d.mkdir(parents=True)
    db=Path(os.environ['NUPLAN_DB_ROOT'])/(r['log_name']+'.db')
    assert db.is_file()
    cmd=[sys.executable,str(root/'run.py'),'planner=ve_hybrid','worker=sequential','scenario_builder.max_workers=1','scenario_builder.db_files='+json.dumps([str(db)]),'scenario_filter.scenario_tokens='+json.dumps([token]),'output_dir='+str(d),'enable_simulation_progress_bar=false','verbose=false','seed=3407','~main_callback.metric_summary_callback','hydra.searchpath=[file://'+str(repo/'configs/hydra')+',pkg://interplan.planning.script.config.common,pkg://interplan.planning.script.config.simulation,pkg://interplan.planning.script.experiments,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.config.simulation,pkg://nuplan.planning.script.experiments]']
    if b=='interplan80':cmd+=['+simulation=default_interplan_benchmark','scenario_filter=interplan10','experiment_name=VE_InterPlan_Development']
    else:cmd+=['+simulation=closed_loop_reactive_agents','scenario_builder=nuplan_challenge','scenario_filter=test14-hard','scenario_filter.log_names=null','scenario_filter.num_scenarios_per_type=null','metric_dir=metrics/closed_loop_reactive_agents']
    (d/'command.json').write_text(json.dumps(cmd,indent=2))
    start=time.time()
    print(time.ctime(),'start',token,flush=True)
    with (d/'console.log').open('w') as stream:
        proc=subprocess.run(cmd,cwd=root,env=dict(os.environ,VE_OUTPUT=str(d),RAD_OUTPUT=str(d),BENCHMARK=b),stdout=stream,stderr=subprocess.STDOUT)
    try:
        assert proc.returncode==0,proc.returncode
        if os.getenv('PREFIX_STEPS'):
            assert (d/'prefix.ok').read_text()==os.environ['PREFIX_STEPS']
            return True
        import pandas as pd
        runner=pd.read_parquet(d/'runner_report.parquet')
        assert len(runner)==1 and runner.succeeded.all()
        p,=(d/'aggregator_metric').glob('*.parquet')
        df=pd.read_parquet(p)
        row=df[df.scenario==token]
        assert len(row)==1 and row.score.notna().all()
        assert (d/'relations.json').is_file()
        steps=[json.loads(l) for l in (d/'steps.jsonl').open()]
        assert len(steps)>0 and len(steps)==len((d/'runtime.jsonl').read_text().splitlines())
        for i,x in enumerate(steps):
            assert x['iteration']==i and sum(x['counts'].values())==x['candidates']
            assert x['counts'].get('vec',0)==(576 if x['branch']=='normal' else 0)
            assert 0<=x['selected']<x['candidates']
        assert row.log_name.iloc[0]==r['log_name']
        if b.startswith('test'):
            assert row.scenario_type.iloc[0]==r['scenario_type']
        record=dict(token=token,signature=signature,ticks=len(steps),score=float(row.score.iloc[0]),started=start,ended=time.time())
        (d/'complete.tmp').write_text(json.dumps(record))
        (d/'complete.tmp').replace(d/'complete.json')
        print(time.ctime(),'done',record,flush=True)
        return True
    except Exception as e:
        import traceback
        (d/'failure.txt').write_text(traceback.format_exc())
        print(time.ctime(),'failed',token,repr(e),flush=True)
        return False
workers=int(os.environ.get('WORKERS',2))
with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    results=list(pool.map(run,jobs))
print('completed',sum(results),len(results))
sys.exit(int(not all(results)))
