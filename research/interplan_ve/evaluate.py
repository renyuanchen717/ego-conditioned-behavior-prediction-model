"""Run the same seed-3407 InterPlan command as the completed local VE baseline."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = Path(os.environ['VE_WORK'])
BASE = WORK / 'baseline/interplan80'
parser = argparse.ArgumentParser()
parser.add_argument('config', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--phase', choices=['smoke', 'panel', 'full'], required=True)
args = parser.parse_args()
out = args.output.resolve()
config = args.config.resolve()
out.mkdir(parents=True, exist_ok=True)
lock = (out/'scheduler.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def load(path):
    return json.loads(path.read_text())

def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

assert load(BASE/'verified_summary.json')['coverage'] == 80
manifest = load(BASE/'scenario_manifest.json')
assert len(manifest) == len({r['token'] for r in manifest}) == 80
panel = [r['token'] for r in load(HERE/'panel.json')['rows']]
tokens = panel[:2] if args.phase == 'smoke' else panel.copy()
if args.phase == 'full':
    # Dispatch long simulations first so one GPU is less likely to finish far ahead
    # of the other. Durations are used only by this offline job queue.
    def baseline_duration(token):
        case = BASE / 'runs' / token
        return (case / 'complete.json').stat().st_mtime - (case / 'command.json').stat().st_mtime

    remaining = [r['token'] for r in manifest if r['token'] not in panel]
    tokens += sorted(remaining, key=baseline_duration, reverse=True)
commit = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain','--untracked-files=no'])
protocol = dict(commit=commit, config=load(config), baseline=load(BASE/'protocol.json'),
                baseline_score=load(BASE/'verified_summary.json')['official_score'],
                data_root=os.environ['NUPLAN_DATA_ROOT'], seed=3407,
                description='Development benchmark with frozen E-NDPNet, Vec-QMDP and route-aware candidate selection')
signature = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
if (out/'protocol.json').exists(): assert load(out/'protocol.json') == protocol
save(out/'protocol.json',protocol)
save(out/'scenario_manifest.json',manifest)
env = dict(os.environ, RESEARCH_CONFIG=str(config), RESEARCH_REPO=str(REPO), ECP_ROOT=str(REPO),
           PYTHONUNBUFFERED='1', BENCHMARK='interplan80')
env['PYTHONPATH'] = os.pathsep.join(map(str,[REPO/'planners/ve_hybrid/runtime',WORK/'backend',WORK/'nuplan',
    Path(env['INTERPLAN_ROOT']),REPO/'research', REPO/'third_party/tuplan_garage']))
jobs = queue.Queue()
state = dict(phase=args.phase,total=80,requested=len(tokens),completed=0,active={},errors=[])
mutex = threading.Lock()
stop = threading.Event()

def update():
    state['updated']=time.time()
    save(out/'status.json',state)

for token in tokens:
    marker=out/'runs'/token/'complete.json'
    if marker.exists():
        assert load(marker)['signature']==signature
        state['completed']+=1
    else: jobs.put(token)

def run(slot):
    while not stop.is_set():
        try: token=jobs.get_nowait()
        except queue.Empty: return
        case=out/'runs'/token
        try:
            assert shutil.disk_usage(out).free>5*2**30, 'Research disk reserve reached'
            if case.exists():
                old=out/'attempts'/token/str(time.time_ns())
                old.parent.mkdir(parents=True,exist_ok=True)
                case.rename(old)
            case.mkdir(parents=True)
            cmd=load(BASE/'runs'/token/'command.json')
            cmd[0:2]=[sys.executable,str(HERE/'run.py')]
            cmd=[('output_dir='+str(case) if x.startswith('output_dir=') else
                  'experiment_name=VE_InterPlan_Development' if x.startswith('experiment_name=') else x) for x in cmd]
            assert 'seed=3407' in cmd
            save(case/'command.json',cmd)
            start=time.time()
            with (case/'console.log').open('w') as stream:
                worker=subprocess.Popen(cmd,cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,
                    env=dict(env,VE_OUTPUT=str(case),RAD_OUTPUT=str(case),CUDA_VISIBLE_DEVICES=str(slot % 2)))
                with mutex:
                    state['active'][str(slot)]=dict(token=token,pid=worker.pid,started=start)
                    update()
                max_mib=0
                while worker.poll() is None:
                    probe=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
                    for line in probe.stdout.splitlines():
                        fields=[v.strip() for v in line.split(',')]
                        if len(fields)==2 and fields[0]==str(worker.pid) and fields[1].isdigit():max_mib=max(max_mib,int(fields[1]))
                    time.sleep(3)
                if worker.returncode: raise RuntimeError(f'worker exit {worker.returncode}')
            runner=pd.read_parquet(case/'runner_report.parquet')
            assert len(runner)==1 and runner.succeeded.all(),runner.to_dict('records')
            metric,=(case/'aggregator_metric').glob('*.parquet')
            assert pd.read_parquet(metric).scenario.eq(token).sum()==1
            save(case/'complete.json',dict(token=token,signature=signature,started=start,ended=time.time(),sampled_peak_gpu_mib=max_mib))
            with mutex: state['completed']+=1
        except Exception as e:
            stop.set()
            failure=dict(token=token,error=repr(e))
            save(case/'error.json',failure)
            with mutex: state['errors'].append(failure)
        finally:
            with mutex:
                state['active'].pop(str(slot),None)
                update()
update()
with ThreadPoolExecutor(4) as pool:list(pool.map(run,range(4)))
state['phase']='failed' if state['errors'] else 'finished' if args.phase=='full' else args.phase+'_complete'
update()
if state['errors']:raise SystemExit(1)
