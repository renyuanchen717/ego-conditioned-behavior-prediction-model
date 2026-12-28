"""Build event-level tables from verified Test14-Hard scenario scores."""
from report_test14 import out,read,pd,np
def main():
    summary=read(out/'summary.json')
    df=pd.read_csv(out/'scenarios.csv',dtype={'token':str})
    assert len(df)==df.token.nunique()==272
    blocks=[]
    for arm in ('A2','A6'):
        a=df['primary_score']
        b=df[arm+'_score']
        events=df[['token','kind','parent','primary_score',arm+'_score','primary_fault',arm+'_fault',
                   arm+'_VRUs',arm+'_vehicles',arm+'_objects']].copy()
        events.columns=['token','type','parent_log','primary_score','score','primary_fault','fault','VRUs','vehicles','objects']
        events['arm']=arm
        events['delta']=b-a
        events['new_zero']=(a>0)&(b==0)
        events['recovered']=(a==0)&(b>0)
        events['new_fault']=events.fault>events.primary_fault
        events['resolved_fault']=events.fault<events.primary_fault
        labels=['new_zero','recovered','new_fault','resolved_fault']
        pair=summary['pairs'][arm+'_vs_primary']
        assert all(events[k].sum()==pair[k] for k in labels)
        blocks.append(events.loc[events[labels].any(axis=1)])
        print(arm,'new zero with new fault',int((events.new_zero&events.new_fault).sum()),
              'new fault and both zero',int((events.new_fault&(a==0)&(b==0)).sum()))
    pd.concat(blocks).sort_values(['arm','delta']).to_csv(out/'events.csv',index=False)
    for arm in summary['arms']:
        cols=['score','no_ego_at_fault_collisions','time_to_collision_within_bound','ego_progress_along_expert_route',
              'ego_is_comfortable','routing_and_prediction','elapsed']
        print(arm,[round(df[arm+'_'+c].mean(),4) for c in cols])
    for key,row in summary['pairs'].items():
        assert row['n']==272 and row['complete'] and abs(df[key].mean()-row['delta'])<1e-8
        print(key,{k:row[k] for k in ['delta','parent_ci95','wins','ties','losses','new_zero','recovered',
                                      'new_fault','resolved_fault','zero_transition_points']})
if __name__=='__main__':main()
