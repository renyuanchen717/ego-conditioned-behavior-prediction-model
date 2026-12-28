"""Select prefix diagnostics from historical logs, without geometry risk labels."""
from pathlib import Path
import json,itertools
work=Path(__file__).resolve().parents[4]/'A576work'
repo=work.parent/'All576'
def select():
    result=[]
    for name,previous in [('interplan80','a2_compact_inter80_v1'),('test14hard_reactive','primary')]:
        rows=json.loads((repo/'results/ve_hybrid'/name/'scenario_manifest.json').read_text())
        pool=[]
        for r in rows:
            token=r['token']
            if token in ['948201ecfe2c560a-s2','d453b49dafae5dd5','d173d3a1c8fb5e8a']:continue
            path=work/previous/name/token/'steps.jsonl'
            if not path.exists():continue
            with path.open() as f:steps=list(map(json.loads,itertools.islice(f,20)))
            if len(steps)<20:continue
            active=sum(s.get('agents_with_candidate_dependent_top1_mode',0)>0 for s in steps)
            changed=sum(s['selected']!=s['cv_selected'] for s in steps)
            spread=sum(min(15,s.get('candidate_forecast_spread_m',0)) for s in steps)/20
            score=active+changed+spread
            pool.append((score,token,r['log_name'],active,changed,spread))
        logs=set()
        for item in sorted(pool,reverse=True):
            if item[2] in logs:continue
            logs.add(item[2])
            result.append(item)
            if len(logs)==3:break
    assert len(result)==6
    return result
if __name__=='__main__':print(','.join(r[1] for r in select()))
