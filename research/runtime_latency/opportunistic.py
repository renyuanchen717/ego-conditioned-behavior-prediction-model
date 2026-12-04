"""Run paired timings only in idle GPU windows between dataset staging batches."""
import json, os, subprocess, time
from pathlib import Path
work=Path(os.environ['VE_WORK']);repo=Path(__file__).resolve().parents[2]
out=work/'runtime-output'
tokens=['168c4e592f1b5984-s1','2d62c3139aa95007-s12','168c4e592f1b5984-s0','7bc92573f75d5a4c-dlgrom','d480a5d2b0fe5fe6-dhgloa']
def busy():
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if len(args)>1 and (args[1].endswith(b'/runtime-output/test14/run.py') or args[1].endswith(b'/research/interplan_ve/run.py')):return True
    return False
for i,token in enumerate(tokens):
    for arm in (['frozen','idm'] if i%2==0 else ['idm','frozen']):
        accepted=out/('opportunity-'+arm)/token
        if accepted.exists():continue
        while True:
            while busy() or int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits']).strip())>30:
                time.sleep(5)
            label='trial-'+arm+'-'+str(time.time_ns())
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
            if arm=='frozen':
                env['VE_SOURCE_OVERRIDE']=str(work/'multi-clearance-tree')
                for k in ('VE_GRAM_LIBRARY','VE_LATERAL_LIBRARY','VE_IDM_LIBRARY','VE_PATH_LIBRARY'):env.pop(k,None)
            else:
                env.update(VE_GRAM_LIBRARY=str(out/'build/gram.so'),VE_LATERAL_LIBRARY=str(out/'build/lateral.so'),VE_IDM_LIBRARY=str(out/'idm-build/idm.so'),VE_PATH_LIBRARY=str(out/'idm-build/idm.so'))
            with (out/(label+'.log')).open('w') as f:
                proc=subprocess.Popen(['bash',str(repo/'research/runtime_latency/launch.sh'),label,token],env=env,stdout=f,stderr=f,start_new_session=True)
                overlap=False
                while proc.poll() is None:
                    if busy():
                        overlap=True
                        # Child group belongs exclusively to this disposable timing probe.
                        import signal
                        try: os.killpg(proc.pid,signal.SIGTERM)
                        except ProcessLookupError: pass
                        proc.wait()
                        break
                    time.sleep(.5)
            if overlap:continue
            if proc.returncode:raise RuntimeError(label)
            case=out/label/token
            assert (case/'complete.json').exists()
            accepted.parent.mkdir(exist_ok=True)
            accepted.symlink_to(case,target_is_directory=True)
            print(arm,token,label,flush=True)
            break
