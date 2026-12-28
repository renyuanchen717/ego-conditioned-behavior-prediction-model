"""Retrospective seven-case routing intervention. Keep diagnostic scores separate."""
from compare_planners import paths,read,work,sha,target,pd,np,json
from a6_paired import extract
from pathlib import Path

panel='test14hard_reactive'
def measure(path):
    marker=path/'complete.json'
    rec=extract(path,marker.stat().st_mtime_ns)
    steps=[json.loads(l) for l in (path/'steps.jsonl').open()]
    met,=(path/'metrics').rglob('no_ego_at_fault_collisions.parquet')
    row=pd.read_parquet(met).iloc[0]
    assert row.scenario_name==path.name
    return rec,steps,int(row.number_of_all_at_fault_collisions_stat_value>0)

def main():
    ref=pd.read_csv(target/'test14_final/scenarios.csv',dtype={'token':str})
    cases=ref[(ref.primary_score>0)&(ref.A2_score==0)&(ref.A6_score==0)]
    assert len(cases)==7
    rows=[]
    for _,x in cases.iterrows():
        token=x.token
        base=work/'primary'/panel/token
        for arm in ('A2','A6'):
            d=work/('route7_'+arm.lower()+'_v1')/panel/token
            prev=paths(panel)[arm]/panel/token
            assert read(d/'complete.json')['signature']==sha(d.parents[1]/'code/SHA256SUMS')
            assert read(d/'relations.json')==read(base/'relations.json')
            assert read(d/'prediction_weights.json')==read(prev/'relations.json')
            a,s,before=measure(prev)
            b,t,after=measure(d)
            _,u,_=measure(base)
            assert a['score']==0 and a['log']==b['log']==x.log and len(s)==len(t)==len(u)
            def divergence(v,w):
                return next((j for j,(p,q) in enumerate(zip(v,w)) if
                    (p['selected_id'],p['brake'])!=(q['selected_id'],q['brake'])),None)
            assert sum(len(v['reactors']) for v in t)<=sum(v['targets'] for v in t)
            for v in t:
                assert len(v['reactors'])<=v['targets']
            first=divergence(s,t)
            cv=next((j for j,(p,q) in enumerate(zip(s,t)) if p['cv_selected']!=q['cv_selected']),None)
            rows.append(dict(arm=arm,token=token,kind=x.kind,primary=x.primary_score,all_score=a['score'],
                routed_score=b['score'],fault_before=before,fault_routed=after,ttc_before=a['time_to_collision_within_bound'],
                ttc_routed=b['time_to_collision_within_bound'],targets=sum(v['targets'] for v in t),
                active=sum(len(v['reactors']) for v in t),first_vs_all=first,first_cv_vs_all=cv,first_vs_primary=divergence(u,t),
                primary_vs_all=divergence(u,s),early_gate_mismatch=sum(set(v['reactors'])!=set(w['reactors'])
                    for v,w in list(zip(u,t))[:divergence(u,t)])))
    table=pd.DataFrame(rows)
    table.to_csv(target/'route7.csv',index=False)
    print(table[['arm','token','routed_score','fault_before','fault_routed','first_vs_all','early_gate_mismatch']].to_string(index=False))
    print(table.groupby('arm')[['routed_score','fault_before','fault_routed','active','targets']].agg(['mean','sum']))
if __name__=='__main__':main()
