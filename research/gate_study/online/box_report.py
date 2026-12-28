"""Summarize candidate changes, without inferring safety outcomes."""
from box_cases import work
import sys,json

def summarize(src):
    data=json.loads((src/'box_replay.json').read_text())
    rows=sum(data.values(),[])
    valid=[r for r in rows if r['positive']]
    stats=dict(n=len(rows),positive=len(valid),final_override=sum(r['final']!=r['before'] for r in valid),
               compact=sum(r['compact'] for r in rows),arms={},gaps={},cases={})
    for k in valid[0]['arms']:
        a=[r['arms'][k] for r in valid]
        stats['arms'][k]=dict(changed=sum(u['index']!=r['before'] for r,u in zip(valid,a)),
            material=sum(u['material'] for u in a),d3=sum(u['d3']>=.5 for u in a),
            d5=sum(u['d5']>=.5 for u in a),d8=sum(u['d8']>=.5 for u in a),
            transfer=sum(u['material'] and max(q-p for p,q in zip(u['before'],u['after']))>.05 for u in a),
            overridden=sum(u['material'] and r['before']!=r['final'] for r,u in zip(valid,a)),
            active=sum(max(u['before'])>0 for u in a))
    for model in ('A4','A5'):
        both=model+'_box_both'
        for arm in (both,model+'_box_guard'):
            changes=[r for r in valid if r['arms'][arm]['material']]
            stats['arms'][arm]['no_top_overlap']=sum(max(r['arms'][model+'_box_top_both']['before'])==0 for r in changes)
            stats['arms'][arm]['same_as_unrestricted']=sum(r['arms'][both]['index']==r['arms'][arm]['index'] for r in changes)
    for k in valid[0]:
        if k.endswith('_gap'):stats['gaps'][k]=sum(r[k]>=.5 for r in valid)
    for token,steps in data.items():
        stats['cases'][token]=dict(valid=sum(r['positive']>0 for r in steps),
            A4=[r['step'] for r in steps if r['arms']['A4_box_both']['material']],
            A5=[r['step'] for r in steps if r['arms']['A5_box_both']['material']],
            different=[r['step'] for r in steps if r['box_model_gap']>=.5])
    print({k:v for k,v in stats.items() if k!='arms'})
    for k,r in stats['arms'].items():
        if k.endswith('_both') or '_box_' in k:print(k,r)
    (src/'box_summary.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':summarize(work/sys.argv[1])
