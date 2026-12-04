import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(sys.argv[1]);frozen=Path(sys.argv[2])
tokens={r['token'] for r in json.loads((root/'scenario_manifest.json').read_text())}
rows=[]
for p in (root/'runs').glob('*/complete.json'):
    token=p.parent.name
    table=pd.read_parquet(next((p.parent/'aggregator_metric').glob('*.parquet')))
    row=table.loc[table.scenario==token]
    assert len(row)==1
    rows.append(row.iloc[0])
assert len(rows)==80 and {r.scenario for r in rows}==tokens
df=pd.DataFrame(rows)
baseline=json.loads(frozen.read_text())['metrics_percent']
metrics={k:float(df[k].mean()*100) for k in baseline}
report={'coverage':len(df),'metrics_percent':metrics,'delta_points':{k:metrics[k]-baseline[k] for k in metrics}}
(root/'quality.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
