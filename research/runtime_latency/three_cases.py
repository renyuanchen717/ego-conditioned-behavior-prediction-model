import json, os, sys, subprocess, shutil
from pathlib import Path
root = Path(os.environ['VE_WORK'])
label, *tokens = sys.argv[1:]
for token in tokens:
    out = root/'runtime-output'/label/token
    assert shutil.disk_usage(root).free > 5*2**30
    out.mkdir(parents=True, exist_ok=False)
    cmd = json.loads((root/'baseline/interplan80/runs'/token/'command.json').read_text())
    cmd[:2] = [sys.executable, str(Path(__file__).with_name('three_inference.py'))]
    cmd = ['output_dir='+str(out) if x.startswith('output_dir=') else x for x in cmd]
    env = dict(os.environ, VE_OUTPUT=str(out), RAD_OUTPUT=str(out))
    with (out/'console.log').open('w') as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    assert (out/'complete.json').exists() or (out/'runner_report.parquet').exists()
