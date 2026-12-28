import os,shutil,subprocess,time,json,psutil
from pathlib import Path
work=Path(os.environ['VE_WORK'])
psutil.cpu_percent()
with (work/'monitor.jsonl').open('a') as f:
    while True:
        time.sleep(30)
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
        print(json.dumps(dict(t=time.time(),gpu=list(map(int,gpu.split(','))),cpu=psutil.cpu_percent(),
            available_gib=psutil.virtual_memory().available/2**30,disk_free_gib=shutil.disk_usage(work).free/2**30)),file=f,flush=True)
