"""Summarize identical callback boundaries and paired per-step subtraction in ms."""
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
def stats(rows):
    values = np.array(rows)
    return dict(mean=values.mean(), **{f'p{n}':np.percentile(values,n) for n in (50,90,95,99)},max=values.max())

report = {}
for name in sys.argv[2:]:
    rows = {}
    for path in sorted((root/name).glob('*/end_to_end.jsonl')):
        if not (path.parent/'complete.json').exists():
            continue
        load = lambda f:[json.loads(line) for line in f.read_text().splitlines()]
        pairs = list(zip(load(path),load(path.parent/'steps.jsonl'),strict=True))[5:]
        assert len(pairs)==13 and all(x['step']==y['iteration'] for x,y in pairs)
        samples = []
        for end, inner in pairs:
            t = inner['timing']
            samples.append(dict(full=end['seconds']*1000,
                        outside=(end['seconds']-t['conditional_inference'])*1000,
                        **{k:v*1000 for k,v in t.items()}))
        rows[path.parent.name]=samples
    if not rows:continue
    rows['all'] = sum(rows.values(),[])
    report[name]={s:{k:stats([r[k] for r in samples]) for k in samples[0]} for s,samples in rows.items()}
print(json.dumps(report,indent=2))
