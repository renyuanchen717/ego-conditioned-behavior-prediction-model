"""Record reproducibility metadata without exporting environment secrets."""
import os,json,platform,subprocess,importlib.metadata,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def command(args):
 try:return subprocess.check_output(args,stderr=subprocess.DEVNULL,text=True).strip()
 except Exception as e:return str(e)
repos={}
for relative in ['.','external/NDPNet','external/M2I','external/nuplan-devkit','external/interPlan','third_party/tuplan_garage']:
 path=R/relative
 if not path.exists():continue
 repos[relative]={'head':command(['git','-C',str(path),'rev-parse','HEAD']),'tracked_diff_sha256':hashlib.sha256(command(['git','-C',str(path),'diff','HEAD']).encode()).hexdigest()}
result=dict(platform=platform.platform(),hostname=platform.node(),python=platform.python_version(),cpu=command(['lscpu']),gpu=command(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader']),slurm_job=os.environ.get('SLURM_JOB_ID'),packages={x.metadata['Name']:x.version for x in importlib.metadata.distributions()},repositories=repos,threads={x:os.environ.get(x) for x in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']})
(R/'research/reports/environment.json').write_text(json.dumps(result,indent=2))
print(result['gpu'])
