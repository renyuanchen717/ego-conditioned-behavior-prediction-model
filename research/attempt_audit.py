"""Record failed/interrupted attempts without conflating them with final coverage."""
import argparse,json
from pathlib import Path

def audit(root):
    protocol=json.loads((root/'protocol.json').read_text())
    expected={row['token'] for row in protocol['rows']}
    attempts=[]
    directories=list((root/'attempts').glob('*')) if (root/'attempts').exists() else []
    directories += [root/token for token in sorted(expected)]
    for directory in directories:
        if not directory.is_dir():continue
        errors=list(directory.glob('*error*.json'))
        archived=directory.parent.name=='attempts'
        if archived or errors:
            started=(directory/'console.log').exists()
            attempts.append(dict(path=str(directory.resolve()),archived=archived,
                completed=(directory/'complete.json').exists(),
                errors={p.name:json.loads(p.read_text()) for p in errors},
                simulation_process_started=started,
                status='recorded_error' if errors else ('interrupted_or_superseded' if started else 'queued_not_started'),
                recorded_steps=sum(1 for _ in (directory/'steps.jsonl').open()) if (directory/'steps.jsonl').exists() else 0))
    completed={token for token in expected if (root/token/'complete.json').exists()}
    result=dict(expected=len(expected),completed=len(completed),missing=sorted(expected-completed),attempts=attempts)
    (root/'attempt_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+',type=Path);a=p.parse_args()
    for root in a.roots:
        result=audit(root);print(root.name,result['completed'],result['expected'],'nonfinal attempts',len(result['attempts']))
