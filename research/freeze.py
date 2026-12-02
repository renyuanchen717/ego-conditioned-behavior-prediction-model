"""Freeze a selected configuration and source before opening target outcomes."""
import argparse,json,hashlib,shutil,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--development',required=True,nargs='+',type=Path);p.add_argument('--reason',required=True);p.add_argument('--code-source',type=Path,default=R/'research');p.add_argument('--allocator',default='');p.add_argument('--seed',type=int,default=0);p.add_argument('--validation',nargs='*',type=Path,default=[]);p.add_argument('--target-informed',action='store_true');p.add_argument('--target-development-manifest',type=Path);a=p.parse_args()
c=json.loads(a.config.read_text())
assert not a.target_development_manifest or a.target_informed,'Target-development rows require explicit target-informed disclosure'
assert c['prediction']=='endp' and not c.get('shared_forecast_ablation')
assert c.get('consistent_tracking') and c.get('full_observation') and c.get('observation_sample_res')==1
assert not c.get('emergency_brake',True)
assert not a.output.exists(),'A freeze cannot be overwritten'
reports=[]
for root in a.development:
 s=json.loads((root/'summary.json').read_text());assert s['complete'],root
 assert not (root/'setup_invalid.json').exists() and not (root/'coverage_limitation.json').exists(),root
 reports.append(dict(path=str(root.resolve()),summary_sha256=hashlib.sha256((root/'summary.json').read_bytes()).hexdigest(),config=s['config'],coverage=s['coverage'],metrics=s['metric_means']))
assert any(report['config']==c for report in reports),'No completed development run of the selected configuration'
selected=next(report for report in reports if report['config']==c)
selected_protocol_path=Path(selected['path'])/'protocol.json'
selected_protocol=json.loads(selected_protocol_path.read_text())
runtime_identity={k:selected_protocol[k] for k in ['weights','configuration_files','external_sources']}
runtime_identity['nonresearch_source']={k:v for k,v in selected_protocol['source'].items() if not k.startswith('research/')}
assert {str(f.relative_to(a.code_source)) for f in a.code_source.rglob('*.py')}=={k.removeprefix('research/') for k in selected_protocol['source'] if k.startswith('research/')},'Selected code file set differs from tested code'
for file in a.code_source.rglob('*.py'):
 key='research/'+str(file.relative_to(a.code_source))
 assert selected_protocol['source'][key]==hashlib.sha256(file.read_bytes()).hexdigest(),('Selected code differs from tested code',key)
a.output.mkdir(parents=True);shutil.copytree(a.code_source,a.output/'code',ignore=shutil.ignore_patterns('__pycache__'))
(a.output/'config.json').write_text(json.dumps(c,indent=2)+'\n')
record=dict(validation_evidence=[dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),data=json.loads(p.read_text())) for p in a.validation],seed=a.seed,runtime_identity=runtime_identity,selected_protocol_sha256=hashlib.sha256(selected_protocol_path.read_bytes()).hexdigest(),allocator=a.allocator,frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reason=a.reason,source_directory=str(a.code_source.resolve()),config=c,development_evidence=reports,target_scores_opened_before_selection=a.target_informed,target_development_rows=json.loads(a.target_development_manifest.read_text()) if a.target_development_manifest else [],source={str(f.relative_to(a.output/'code')):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.output/'code').rglob('*.py')},target_manifests={name:hashlib.sha256((R/'configs'/name).read_bytes()).hexdigest() for name in ['test14hard_reactive_manifest.json','interplan80_manifest.json']},supplied_pdm_reference=75,targets=dict(test14_strictly_above=75,test14_stretch=80,interplan_at_least=65))
(a.output/'selection.json').write_text(json.dumps(record,indent=2)+'\n');print(a.output.resolve())
