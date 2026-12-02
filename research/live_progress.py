"""Read-only evaluation monitor. Atomic snapshots and append-only change history."""
import argparse, datetime, json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAMES=['reference_test14_seed0','reference_interplan80_seed0','final_v1_test14','final_v1_interplan80','final_v2_test14','final_v2_interplan80','final_v3_test14','final_v3_interplan80','final_v3_latency','final_v3_blockage_latency','final_v1_latency','lattice_dev13','lattice_interdev17','lattice_crash10','lattice_any_dev13','lattice_any_interdev17','lattice_any_crash10']
def snapshot():
 rows=[]
 for name in NAMES:
  root=ROOT/'outputs/research'/name
  if not (root/'protocol.json').exists(): continue
  protocol=json.loads((root/'protocol.json').read_text()); expected=protocol['rows']
  completed=sum((root/r['token']/'complete.json').exists() for r in expected)
  errors=[r['token'] for r in expected if (root/r['token']/'error.json').exists() and not (root/r['token']/'complete.json').exists()]
  state='complete' if completed==len(expected) else 'incomplete'
  if (root/'orchestration_status.json').exists() and state!='complete':state=json.loads((root/'orchestration_status.json').read_text())['state']
  row=dict(run=name,state=state,completed=completed,expected=len(expected),errors=errors)
  summary=root/'summary.json'
  if summary.exists():
   s=json.loads(summary.read_text())
   if s.get('complete') and completed==len(expected):row['complete_score']=s['metric_means']['score']
  rows.append(row)
 end_time=os.environ.get('SLURM_JOB_END_TIME')
 allocation_ends=datetime.datetime.fromtimestamp(int(end_time),datetime.timezone.utc).isoformat() if end_time else 'unknown'
 return dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),allocation_ends=allocation_ends,note='Subset experiments are not full benchmark results. V2 and lattice prototypes are target-informed. Throughput latency is not isolated latency.',runs=rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args();dest=ROOT/'research/progress';dest.mkdir(exist_ok=True);previous=None
 while True:
  s=snapshot();body=json.dumps(s,indent=2)+'\n';tmp=dest/'latest.json.tmp';tmp.write_text(body);tmp.replace(dest/'latest.json')
  lines=['LIVE RESEARCH STATUS',s['updated_utc'],s['note'],'Allocation ends: '+s['allocation_ends'],'']
  for r in s['runs']:lines.append(f"{r['run']}: {r['completed']}/{r['expected']}; {r['state']}; errors={len(r['errors'])}"+(f"; full-run score={r['complete_score']:.6f}" if 'complete_score' in r else ''))
  tmp=dest/'latest.txt.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(dest/'latest.txt')
  signature=json.dumps(s['runs'],sort_keys=True)
  if signature!=previous:
   with (dest/'events.jsonl').open('a') as f:f.write(json.dumps(s)+'\n')
   previous=signature
  if not a.watch:break
  time.sleep(30)
if __name__=='__main__':main()
