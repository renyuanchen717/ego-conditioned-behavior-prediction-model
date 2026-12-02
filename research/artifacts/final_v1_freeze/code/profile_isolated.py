"""Run a sequential profile and verify that its GPU work remained isolated."""
import argparse,json,subprocess,sys,time,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--freeze',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();out=a.output.resolve()
def gpu_processes():
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
 return [int(x) for x in text.splitlines() if x.strip().isdigit()]
assert not gpu_processes(),'GPU is not idle; do not call a contended run isolated'
hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],text=True)
cmd=[sys.executable,str(R/'research/launch.py'),'--config',str(a.freeze/'config.json'),'--code-source',str(a.freeze/'code'),'--manifest',str(R/'research/manifests/latency4.json'),'--output',str(out),'--workers','1']
selection=json.loads((a.freeze/'selection.json').read_text())
cmd+=['--allocator',selection.get('allocator',''),'--seed',str(selection['seed'])]
process=subprocess.Popen(cmd);checks=[];violations=[]
while process.poll() is None:
 pids=gpu_processes();foreign=[]
 for pid in pids:
  result=subprocess.run(['ps','-p',str(pid),'-o','args='],capture_output=True,text=True)
  if result.returncode==0 and str(out/'code/run.py') not in result.stdout:foreign.append(pid)
 checks.append(dict(time=time.time(),gpu_pids=pids,foreign_pids=foreign))
 if len(pids)>1 or foreign:violations.append(checks[-1])
 time.sleep(5)
out.mkdir(parents=True,exist_ok=True)
report=dict(verified=not violations and process.returncode==0,hardware=hardware,process_checks=checks,violations=violations,workers=1,warmup_steps_per_scenario=5,scope='four target-disjoint development scenarios, sequential on an otherwise idle GPU')
(out/'isolation.json').write_text(json.dumps(report,indent=2)+'\n')
assert report['verified'],report
