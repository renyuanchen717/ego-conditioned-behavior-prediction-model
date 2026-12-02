"""Build a measured full-benchmark report; refuses incomplete or mismatched runs."""
import argparse,json,csv,hashlib
from pathlib import Path
from summarize import summarize
from attempt_audit import audit
from audit_decisions import audit as audit_decisions
p=argparse.ArgumentParser()
for name in ['freeze','test14','interplan','reference-test14','reference-interplan','latency','output']:p.add_argument('--'+name,required=True,type=Path)
a=p.parse_args();freeze=json.loads((a.freeze/'selection.json').read_text());runs={}
for name,root,count in [('test14',a.test14,272),('interplan',a.interplan,80),('reference_test14',a.reference_test14,272),('reference_interplan',a.reference_interplan,80)]:
 protocol=json.loads((root/'protocol.json').read_text());assert protocol['seed']==freeze['seed'],('Seed mismatch',name)
 s=summarize(root);assert s['complete'] and s['coverage']['completed']==count,(name,s['coverage']);runs[name]=s
 if not name.startswith('reference'):
  protocol=json.loads((root/'protocol.json').read_text());assert protocol['config']==freeze['config']
  assert protocol.get('allocator','')==freeze.get('allocator','')
  for key in ['weights','configuration_files','external_sources']:assert protocol[key]==freeze['runtime_identity'][key],key
  assert {k:v for k,v in protocol['source'].items() if not k.startswith('research/')}==freeze['runtime_identity']['nonresearch_source']
  for file,digest in freeze['source'].items():assert protocol['source']['research/'+file]==digest,file
  name_manifest='test14hard_reactive_manifest.json' if name=='test14' else 'interplan80_manifest.json'
  assert hashlib.sha256(Path(protocol['manifest']).read_bytes()).hexdigest()==freeze['target_manifests'][name_manifest]
isolation=json.loads((a.latency/'isolation.json').read_text());assert isolation['verified'], 'Latency isolation was not verified'
latency_protocol=json.loads((a.latency/'protocol.json').read_text());assert latency_protocol['seed']==freeze['seed']
assert latency_protocol.get('allocator','')==freeze.get('allocator','')
for key in ['weights','configuration_files','external_sources']:assert latency_protocol[key]==freeze['runtime_identity'][key],key
for file,digest in freeze['source'].items():assert latency_protocol['source']['research/'+file]==digest,file
latency=summarize(a.latency);assert latency['complete'] and latency['config']==freeze['config']
a.output.mkdir(parents=True,exist_ok=True)
selection_audits={name:audit_decisions(root) for name,root in [('test14',a.test14),('interplan',a.interplan)]}
assert all(s['passed'] for s in selection_audits.values()),selection_audits
comparison=[]
for name in ['test14','interplan']:
 s=runs[name];reference={x['token']:x for x in runs['reference_'+name]['per_scenario']}
 assert reference.keys()=={x['token'] for x in s['per_scenario']}
 for row in s['per_scenario']:
  comparison.append(dict(benchmark=name,**row,pdm_local_score=reference[row['token']]['score'],delta_vs_local_pdm=row['score']-reference[row['token']]['score']))
fields=list(dict.fromkeys(k for row in comparison for k in row))
with (a.output/'scenario_results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(comparison)
metrics={}
for name,s in runs.items():
 metrics[name]=dict(attempt_audit=audit(dict(test14=a.test14,interplan=a.interplan,reference_test14=a.reference_test14,reference_interplan=a.reference_interplan)[name]),score=s['metric_means']['score'],coverage=s['coverage'],metrics=s['metric_means'],metric_coverage=s['metric_coverage'],latency_contended=s['latency_wall_s'])
report=dict(selection_audits=selection_audits,freeze=freeze,benchmarks=metrics,isolated_latency=latency,isolation=isolation,scenario_results=str((a.output/'scenario_results.csv').resolve()),targets=dict(test14_met=runs['test14']['metric_means']['score']>75,interplan_met=runs['interplan']['metric_means']['score']>=65,test14_stretch_met=runs['test14']['metric_means']['score']>=80))
report['report_tool_sources']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['final_report.py','summarize.py','attempt_audit.py','audit_decisions.py','profile_isolated.py']}
report['target_gaps_points']=dict(test14_to_75=max(0.,75-runs['test14']['metric_means']['score']),test14_to_80=max(0.,80-runs['test14']['metric_means']['score']),interplan_to_65=max(0.,65-runs['interplan']['metric_means']['score']))
(a.output/'measured_results.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['MEASURED FROZEN PLANNER RESULTS','Configuration: '+freeze['config']['name'],'Frozen UTC: '+freeze['frozen_utc'],'Local target outcomes unopened before selection: '+str(not freeze['target_scores_opened_before_selection']),'','Benchmark | selected score | local PDM score | completed / expected']
for name in ['test14','interplan']:
 s=runs[name];lines.append(f"{name} | {s['metric_means']['score']:.6f} | {runs['reference_'+name]['metric_means']['score']:.6f} | {s['coverage']['completed']} / {s['coverage']['expected']}")
lines+=['','Supplied PDM reference:75; the local reproduction above is measured separately.','The reported target scores use all configured scenarios, with standard reactive','observations/controllers and official metric aggregation. Scenario CSV includes','every token, metric, baseline delta, and scenario type.','',f"Isolated planner latency: median{latency['latency_wall_s']['median']*1000:.2f}ms; p95{latency['latency_wall_s']['p95']*1000:.2f}ms.",f"Warm-up: first{latency['warmup_excluded_per_scenario']}steps excluded per scenario; {latency['measured_steps']}measured steps.",f"Mean candidate count:{latency['mean_candidates']:.3f}; counts and measured-step frequencies:{latency['candidate_count_distribution']}.",'Stages (median / p95 milliseconds):']
for key,value in latency['timing_breakdown_s'].items():lines.append(f"  {key}: {value['median']*1000:.3f} / {value['p95']*1000:.3f}")
lines+=['Grouped stages (median / p95 milliseconds):']
for key,value in latency['latency_groups_s'].items():lines.append(f"  {key}: {value['median']*1000:.3f} / {value['p95']*1000:.3f}")
lines+=['Do not sum stage p95 values. True wall latency includes logging and return setup.','Full-benchmark pooled latency is contended and appears separately in JSON.','', 'Interpretation and failure analysis: see the accompanying research report.']
(a.output/'MEASURED_RESULTS.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:12]))
