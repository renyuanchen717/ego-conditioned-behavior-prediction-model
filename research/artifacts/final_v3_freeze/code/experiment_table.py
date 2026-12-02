"""Update development summaries; target results require an explicit opt-in."""
import argparse,csv,json
from pathlib import Path
from summarize import summarize
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--include-targets',action='store_true');a=p.parse_args()
rows=[]
for protocol in sorted((R/'outputs/research').glob('*/protocol.json')):
 root=protocol.parent;meta=json.loads(protocol.read_text())
 if meta['benchmark'] in ['test14hard_reactive','interplan80'] and not a.include_targets:continue
 if (root/'setup_invalid.json').exists():continue
 if not list(root.glob('*/complete.json')):continue
 s=summarize(root);lat=s['latency_wall_s'] or {}
 rows.append(dict(experiment=root.name,config=s['config']['name'],scope=Path(meta['manifest']).stem,complete=s['complete'],completed=s['coverage']['completed'],expected=s['coverage']['expected'],score=s['metric_means'].get('score'),median_s=lat.get('median'),p95_s=lat.get('p95'),latency_context='concurrent experiments unless explicitly isolated',coverage_limitation=(root/'coverage_limitation.json').exists(),changed_from_cv=s['changed_from_cv_fraction'],candidates=s['mean_candidates'],protocol=str(protocol)))
with (R/'research/reports/experiments.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []);writer.writeheader();writer.writerows(rows)
print('Recorded',len(rows),'experiment summaries')
