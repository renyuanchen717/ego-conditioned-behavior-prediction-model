"""Compare fixed G5, M2I and all-target routing on the same selected scenarios."""
from route_report import panel,measure,paths,work,sha,target,read,pd,np,json
def main():
    route=pd.read_csv(target/'route7.csv',dtype={'token':str})
    assert len(route)==14 and not route.duplicated(['arm','token']).any()
    rows=[]
    for _,x in route.iterrows():
        d=work/('g5route7_'+x.arm.lower()+'_v1')/panel/x.token
        prev=paths(panel)[x.arm]/panel/x.token
        code=d.parents[1]/'code'
        assert read(d/'complete.json')['signature']==sha(code/'SHA256SUMS')
        assert read(d/'relations.json')==read(prev/'relations.json')
        assert sha(code/'G5.pt')==sha(work.parent/'WOMD_interaction/gate_study/independent_247/G5.pt')
        a,s,old=measure(prev)
        b,t,fault=measure(d)
        assert a['log']==b['log'] and old==x.fault_before and len(s)==len(t)
        counts=np.asarray([json.loads(l) for l in (d/'g5.jsonl').open()])
        assert len(counts)==sum(r['targets']>0 for r in t)
        used,total,changed,targets=counts.sum(0)
        assert targets==sum(r['targets'] for r in t) and used<=total and changed<=targets
        first=next((j for j,(p,q) in enumerate(zip(s,t)) if
            (p['selected_id'],p['brake'])!=(q['selected_id'],q['brake'])),None)
        rows.append(dict(arm=x.arm,token=x.token,kind=x.kind,primary=x.primary,all_score=x.all_score,
             M2I_score=x.routed_score,G5_score=b['score'],all_fault=old,M2I_fault=x.fault_routed,G5_fault=fault,
             all_ttc=x.ttc_before,M2I_ttc=x.ttc_routed,G5_ttc=b['time_to_collision_within_bound'],
             M2I_active=x.active,M2I_total=x.targets,G5_plan_active=used,G5_plan_total=total,
             G5_varying=changed,G5_targets=targets,G5_first_vs_all=first))
    df=pd.DataFrame(rows)
    df.to_csv(target/'gate7.csv',index=False)
    print(df[['arm','token','M2I_score','G5_score','all_fault','M2I_fault','G5_fault']].to_string(index=False))
    for key,g in df.groupby('arm'):
        print(key,'G5 scores',g.G5_score.mean(),(g.G5_score>0).sum(),'faults',g.G5_fault.sum(),'TTC',g.G5_ttc.mean(),
              'activation',g.G5_plan_active.sum()/g.G5_plan_total.sum(),'varying',g.G5_varying.sum()/g.G5_targets.sum())
if __name__=='__main__':main()
