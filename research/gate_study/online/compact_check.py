"""Compare separate closed-loop prefixes and same-input output checks independently."""
import json
import numpy as np
from check import work

def rows(d,key):
    return [json.loads(s) for s in (d/f'{key}.jsonl').open()]

def run():
    folder=work/'a2_compact_check'
    summary=[]
    for marker in sorted(folder.glob('*/*/prefix.ok')):
        d=marker.parent
        key=d.relative_to(folder)
        ref=work/'a2_closed_v1'/key
        exact=work/'a2_compact_exact'/key
        proof=rows(exact,'compact_exact')
        assert [x['step'] for x in proof]==list(range(12))
        assert (exact/'prefix.ok').is_file()
        old,new=rows(ref,'steps')[:12],rows(d,'steps')
        assert len(old)==len(new)==12
        fields=['selected','selected_id','brake','cv_selected','initial','targets','candidates','memo_rows',
                'branch','changed_safety','agents_with_candidate_dependent_top1_mode']
        diff={k:[i for i,(a,b) in enumerate(zip(old,new)) if a.get(k)!=b.get(k)] for k in fields}
        audit=json.loads((d/'a2_audit.json').read_text())
        assert audit['same_modes'] and int((d/'scoring.ok').read_text())==audit['rows']
        item=dict(token=d.name,steps=len(new),targets=new[0]['targets'],cross_run_differences=diff,
                  first_audit=audit,exact_steps=len(proof),exact_rows=sum(x['rows'] for x in proof))
        with np.load(work/'panel'/key/'first_step.npz') as a,np.load(d/'first_step.npz') as b:
            item['raw_max_abs_by_column']=abs(a['raw']-b['raw']).max(axis=(0,1)).tolist()
            for k in ('tracked4','tracked8','cv_scores','ids'):
                np.testing.assert_array_equal(a[k],b[k])
        if (work/'a2_replay_v1'/key).exists():
            with np.load(work/'a2_replay_v1'/key/'first_step.npz') as a,np.load(d/'first_step.npz') as b:
                item['first_xy_drift']=float(abs(a['predictions'][:,:,:,:2]-b['predictions'][:,:,:,:2]).max())
                for k in ['raw','tracked8','scores','cv_scores']:
                    np.testing.assert_array_equal(a[k],b[k])
        for label,src in [('expanded',ref),('compact',d)]:
            t=rows(src,'runtime')[3:12]
            item[label]={k:float(np.mean([z[k] for z in t])*1000) for k in ('conditional_erd','conditional_inference','elapsed')}
        summary.append(item)
    assert len(summary)==3
    (folder/'versus_expanded.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': run()
