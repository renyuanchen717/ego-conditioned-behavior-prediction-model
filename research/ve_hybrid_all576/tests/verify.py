"""Compare disabled mode with the original local-model winner-only evaluation."""
from pathlib import Path
import numpy as np
import json,os
work=Path(os.environ['VE_WORK'])
def first(path):return json.loads((path/'steps.jsonl').open().readline())
proof={}
for flag in (work/'disabled_panel').glob('*/*/prefix.ok'):
    d=flag.parent
    original=work.parent/'VE_eval/results'/d.parent.name/d.name
    actual=np.load(d/'first_step.npz',allow_pickle=True)
    reference=np.load(original/'first_step.npz',allow_pickle=True)
    a,b=first(d),first(original)
    print(d.name,a['selected'],b['selected'])
    errors={}
    for k in ('raw','tracked4','tracked8','predictions','scores','cv_scores'):
        if actual[k].dtype==object:
            assert reference[k].item()==actual[k].item()==None
            continue
        errors[k]=float(np.max(abs(actual[k]-reference[k]),initial=0))
        print(k,errors[k])
        np.testing.assert_allclose(actual[k],reference[k],rtol=0,atol=2e-4 if k=='predictions' else 0)
    for k in ('selected','cv_selected','brake','road_intervention','collision_times_s','ttc_times_s','nearfield_cv_safe'):
        assert a[k]==b[k],k
    np.testing.assert_array_equal(actual['raw'][a['selected']],reference['raw'][b['selected']])
    proof[d.name]=dict(max_abs_error=errors,selected=a['selected'],safety_equal=True)
assert len(proof)==2
(work/'regression.json').write_text(json.dumps(proof,indent=2))
