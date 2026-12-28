"""Compare A4 planner decisions with and without shadow logging."""
from pathlib import Path
import json,sys
work=Path(__file__).resolve().parents[4]/'A576work'
def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]
def main(run):
    source=work/run
    details={}
    for flag in source.glob('*/*/prefix.ok'):
        path=flag.parent
        ref=work/'joint_compact_audit2'/path.relative_to(source)
        n=int(flag.read_text())
        old,new=rows(ref/'steps.jsonl'),rows(path/'steps.jsonl')
        assert len(new)==len(old)==n
        shadow=rows(path/'shadow.jsonl')
        assert [r['step'] for r in shadow]==[r['iteration'] for r in new if r['targets']]
        assert int((path/'scoring.ok').read_text())==json.loads((path/'joint_audit.json').read_text())['rows']
        summary={k:sum(x[k]!=y[k] for x,y in zip(old,new)) for k in ['selected','brake','targets','candidates','selected_hash','raw_hash','track_hash','selected_id','cv_selected']}
        summary['rows']=len(shadow)
        for name in ['A4','A5']:
            summary[name]=sum(r[name]['other']!=r['before'] for r in shadow)
        summary['disagree']=sum(r['A4']['other']!=r['A5']['other'] for r in shadow)
        details[path.name]=summary
    assert len(details)==3
    print(details)
    (source/'shadow_check.json').write_text(json.dumps(details,indent=2))
if __name__=='__main__':main(sys.argv[1])
