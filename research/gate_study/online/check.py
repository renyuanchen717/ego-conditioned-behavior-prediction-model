"""Compare matching first-step references, ego tracking, CV scoring and A2 audits."""
import json
from pathlib import Path
import sys
import numpy as np

work=Path(__file__).resolve().parents[4]/'A576work'
def check(run):
    rows=[]
    for path in sorted((work/run).glob('*/*/command.json')):
        d=path.parent
        ref=work/'panel'/d.parent.name/d.name
        row=json.loads((d/'a2_audit.json').read_text())
        with np.load(ref/'first_step.npz') as a,np.load(d/'first_step.npz') as b:
            for k in ('raw','tracked8','tracked4','ids'):
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_allclose(a['cv_scores'],b['cv_scores'],rtol=0,atol=1e-10)
            assert int((d/'scoring.ok').read_text())==row['rows']==len(b['scores'])
            assert np.isfinite(b['predictions']).all() and np.isfinite(b['scores']).all()
            np.testing.assert_allclose(a['predictions'][:,:,0],b['predictions'][:,:,0])
            row.update(token=d.name,changed_scores=int((abs(a['scores']-b['scores'])>1e-8).sum()),
                       first_selected=[json.loads((k/'steps.jsonl').open().readline())['selected'] for k in [ref,d]])
        rows.append(row)
    assert rows
    print(json.dumps(rows,indent=2))
    (work/run/'check.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':check(sys.argv[1])
