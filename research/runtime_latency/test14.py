"""Reuse the frozen Test14 runner, release manifest, CRC checks and streaming reader."""
import fcntl, json, os, queue, shutil, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
work=Path(os.environ['VE_WORK'])
repo=Path(os.environ['ECP_ROOT'])
frozen=work/'test14-frozen'
sys.path.insert(0,str(frozen))
import common, flow
from acquire import catalog
out=work/'runtime-output/test14'
out.mkdir(exist_ok=True)
lock=(out/'scheduler.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stage=out/'stage'
stage.mkdir(exist_ok=True)
commit=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
assert not subprocess.check_output(['git','-C',repo,'status','--porcelain','--untracked-files=no'])
common.D=out
common.STAGE=flow.STAGE=stage
common.P={'accelerated':(repo.name,commit,'multi_clearance','multiple-clearances')}
runner=out/'run.py'
if not runner.exists():shutil.copyfile(frozen/'run.py',runner)
assert common.sha(runner)==common.sha(frozen/'run.py')
release=common.load(work/'experiments/multiple-clearances/release_verification.json')
for asset in release['weights'].values():assert common.sha(Path(asset['path']))==asset['sha256']
backend=common.sha(work/'backend/python_planner/vec_qmdp_closed_planner.so')
assert backend==release['backend_sha256']
libs={k:common.sha(Path(os.environ[k])) for k in ('VE_GRAM_LIBRARY','VE_LATERAL_LIBRARY')}
record=dict(commit=commit,runner=common.sha(runner),base_freeze=common.sha(frozen/'freeze.json'),libs=libs,backend=backend)
freeze=out/'freeze.json'
if freeze.exists():assert common.load(freeze)==record
else:common.save(freeze,record)
sig=common.sha(freeze)
def done(r):
    d=out/'runs/accelerated'/r['token']
    if not (d/'complete.json').is_file():return False
    m=common.load(d/'complete.json')
    assert m['signature']==sig and common.sha(d/m['metric'])==m['metric_sha256']
    return True
by={}
for r in common.M:by.setdefault(r['log_name']+'.db',[]).append(r)
plan=common.load(frozen/'batches.json')
remote=None
for names in [plan['local'],*plan['batches']]:
    for offset in range(0,len(names),6):
        paths={}
        jobs=queue.Queue()
        for n in names[offset:offset+6]:
            if all(done(r) for r in by[n]):continue
            db=common.LOCAL/n
            if not db.is_file():
                db=stage/n
                if remote is None:
                    remote,entries=catalog('nuplan-v1.1_test.zip')
                    assert remote.tag==plan['etag'] and remote.size==plan['size']
                    members={Path(i.filename).name:i for i in entries if Path(i.filename).name in by}
                assert shutil.disk_usage(stage).free>6*2**30+members[n].file_size
                flow.acquire_db(remote,members[n],db)
            paths[n]=db
            for r in by[n]:
                if not done(r):jobs.put((r,db))
        def run(slot):
            while True:
                try:r,db=jobs.get_nowait()
                except queue.Empty:return
                assert shutil.disk_usage(out).free>5*2**30
                common.one('accelerated',r,slot%2,db)
        with ThreadPoolExecutor(4) as pool:list(pool.map(run,range(4)))
        for n,db in paths.items():
            assert all(done(r) for r in by[n])
            if db.parent==stage:
                assert db.resolve().parent==stage and not db.is_symlink()
                db.unlink()
        common.save(out/'status.json',dict(completed=sum(done(r) for r in common.M),total=len(common.M)))
assert all(done(r) for r in common.M)
frames=[]
for r in common.M:
    d=out/'runs/accelerated'/r['token']
    m=common.load(d/'complete.json')
    df=common.pd.read_parquet(d/m['metric'])
    row=df[df.scenario==r['token']]
    assert len(row)==1 and row.scenario_type.item()==r['scenario_type']
    frames.append(row.iloc[0])
df=common.pd.DataFrame(frames)
reference=common.load(frozen/'final.json')['multi']['metrics_percent']
metrics={k:float(100*df[k].mean()) for k in reference}
df.to_csv(out/'per-scenario.csv',index=False)
common.save(out/'quality.json',dict(coverage=len(df),metrics_percent=metrics,delta_points={k:metrics[k]-reference[k] for k in reference}))
