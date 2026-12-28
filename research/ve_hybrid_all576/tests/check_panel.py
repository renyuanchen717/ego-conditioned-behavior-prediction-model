from pathlib import Path
import json,os
work=Path(os.environ['VE_WORK'])
proof={'disabled':json.loads((work/'regression.json').read_text()),'runs':{}}
for name in ('panel','final_intervention'):
    paths=list((work/name).glob('*/*/prefix.ok'))
    assert len(paths)==(10 if name=='panel' else 1),(name,len(paths))
    for flag in paths:
        d=flag.parent
        steps=[json.loads(x) for x in (d/'steps.jsonl').open()]
        assert len(steps)==3
        for r in steps:
            assert sum(r['counts'].values())==r['candidates']
            if r['branch']=='normal':assert r['counts']['vec']==576
            assert r['candidates']==len(r['scores'])==len(r['cv_scores'])
        if steps[0]['targets']:assert int((d/'scoring.ok').read_text())==steps[0]['candidates']
        row=dict(counts=[r['counts'] for r in steps],reactors=[len(r['reactors']) for r in steps],selected=[r['selected_id'] for r in steps],
            spread=[r.get('candidate_forecast_spread_m',0.) for r in steps],scorer_checked=(d/'scoring.ok').exists())
        if (d/'prediction.json').exists():row['prediction']=json.loads((d/'prediction.json').read_text())
        if name=='final_intervention':
            test=json.loads((d/'controlled_integration.json').read_text())
            assert test['passed'] and test['far']['ttc']>test['crossing']['ttc']
            proof['intervention']=test
            proof['batch_profile']=json.loads((d/'batches.json').read_text())
            assert max(row['spread'])>0
        proof['runs'][d.name]=row
assert any(0 in r['reactors'] for r in proof['runs'].values())
assert any(c.get('detour') for r in proof['runs'].values() for c in r['counts'])
(work/'checks.json').write_text(json.dumps(proof,indent=2))
print('Validated',len(proof['runs']),'prefixes')
