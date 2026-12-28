from pathlib import Path
import os,sys,json,hashlib,subprocess,platform
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
repo=Path(os.environ['ECP_ROOT'])
work=Path(os.environ['VE_WORK'])
def git(*args):return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
def verify():
    files={k:Path(os.environ[k]) for k in ['ERD6_CHECKPOINT','M2I_CHECKPOINT','NDPNET_CHECKPOINT','VE_GRAM_LIBRARY','VE_LATERAL_LIBRARY','RESEARCH_CONFIG']}
    files.update({name:Path(os.environ['LOCAL_M2I'])/name/'best.pt' for name in ['pair_vp','pair_vc']})
    files['backend']=repo/'planners/ve_hybrid/source/python_planner/vec_qmdp_closed_planner.so'
    checks={k:digest(p) for k,p in files.items()}
    expected=json.loads((work.parent/'WOMD_interaction/test_m2i_vp_vc/metrics.json').read_text())['weights_sha256']
    for k in ['pair_vp','pair_vc','ERD6_CHECKPOINT']:
        assert checks[k]==expected['E-NDPNet-30' if k=='ERD6_CHECKPOINT' else k]
    assert checks['M2I_CHECKPOINT']=='f8ee2780db3129b0fb1afeba98ece25955e262317633018a39fadcdea6039107'
    assert checks['NDPNET_CHECKPOINT']=='c437f3148045b6391a030104bf16005e2d41bee2bb208382fe44fed62413335a'
    paths=['research','planners','runtime','src','third_party','configs']
    assert not git('status','--porcelain','--untracked-files=no','--',*paths)
    protocol=dict(source=git('log','-1','--format=%H','--',*paths),base='0079dfd03dcf0e1dc19cda19ba8e20fd43c475e4',
        reference='e037fad8d0b79d6bc875db194c53ab4bea9e4dc2',seed=3407,hashes=checks,config=json.loads(files['RESEARCH_CONFIG'].read_text()),
        manifests={b:digest(repo/'results/ve_hybrid'/b/'scenario_manifest.json') for b in ['interplan80','test14hard_reactive']})
    p=work/'primary/protocol.json'
    p.parent.mkdir(exist_ok=True)
    if p.exists():assert json.loads(p.read_text())==protocol,'Protocol changed. Use an isolated run.'
    else:
        p.write_text(json.dumps(protocol,indent=2))
        (p.parent/'environment.txt').write_text(platform.platform()+'\n'+sys.version+'\n'+subprocess.check_output(['nvidia-smi'],text=True)+subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    return digest(p)
if __name__=='__main__':print(verify())
