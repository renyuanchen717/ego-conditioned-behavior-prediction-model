import time,json,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[3]/'A576work'
print(time.ctime())
for name,n in [('interplan80',80),('test14hard_reactive',272)]:
    path=root/'primary'/name
    markers=[json.loads(x.read_text()) for x in path.glob('*/complete.json')]
    scores=[m['score'] for m in markers]
    running=[x.parent for x in path.glob('*/command.json') if not (x.parent/'complete.json').exists()]
    print(name,len(scores),'/',n,'mean',round(statistics.mean(scores)*100,4) if scores else None,'unverified',len(running))
    print('active samples',[(d.name,sum(1 for _ in (d/'steps.jsonl').open())) for d in sorted(running,key=lambda d:d.stat().st_mtime)[-5:] if (d/'steps.jsonl').exists()])
log=root/'monitor.jsonl'
if log.exists():print(log.read_text().splitlines()[-1:])
