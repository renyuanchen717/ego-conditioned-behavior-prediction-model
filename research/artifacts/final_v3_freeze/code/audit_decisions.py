"""Audit recorded maximum-score selection and its deterministic tie policy."""
import argparse,json,math
from pathlib import Path

def audit(root):
    config=json.loads((root/'config.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    result=dict(steps=0,highest_score_violations=0,tie_policy_violations=0,emergency_overrides=0,valid_forecast_target_steps=0,no_valid_forecast_target_steps=0,reactor_steps=0,examples=[])
    for row in protocol['rows']:
        path=root/row['token']/'steps.jsonl'
        if not path.exists():continue
        for line in path.open():
            s=json.loads(line);scores=s['scores']
            if not scores:continue
            result['steps']+=1;best=max(scores);tied=[i for i,v in enumerate(scores) if v==best];expected=tied[0]
            if config.get('progress_tie') and best>0:expected=max(tied,key=lambda i:(s['raw_progress_m'][i],-i))
            if config.get('risk_tie') and best==0:
                def key(i):
                    collision=s['collision_times_s'][i];ttc=s['ttc_times_s'][i]
                    return (math.prod(r[i] for r in s['multi_metrics'][1:]),min(collision if collision is not None else math.inf,8),min(ttc if ttc is not None else math.inf,8),-i)
                expected=max(tied,key=key)
            wrong_score=scores[s['selected']]!=best;wrong_tie=s['selected']!=expected
            result['highest_score_violations']+=wrong_score;result['tie_policy_violations']+=wrong_tie;result['emergency_overrides']+=bool(s['brake'])
            result['valid_forecast_target_steps' if s['targets'] else 'no_valid_forecast_target_steps']+=1
            result['reactor_steps']+=bool(s['reactors'])
            if (wrong_score or wrong_tie or s['brake']) and len(result['examples'])<10:result['examples'].append(dict(token=row['token'],iteration=s['iteration'],selected=s['selected'],expected=expected))
    result['passed']=result['steps']>0 and not any(result[k] for k in ['highest_score_violations','tie_policy_violations','emergency_overrides'])
    (root/'selection_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+',type=Path);a=p.parse_args()
    for root in a.roots:
        result=audit(root);print(root.name,result);assert result['passed']
