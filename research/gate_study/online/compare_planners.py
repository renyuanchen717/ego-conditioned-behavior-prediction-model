"""Paired scores, safety transitions and official collision counts for completed scenes."""
from a6_paired import extract,sha,work,here,dest,read,fields,pd,np,json
from functools import lru_cache
import sys,time,os
target=work/'planner_comparison_v1'
target.mkdir(exist_ok=True)
panels={'interplan80':80,'test14hard_reactive':272}
def paths(b):
    return {'primary':work/'primary','A2':work/('a2_compact_inter80_v1' if b=='interplan80' else 'a2_compact_test14_v1'),'A6':dest}

@lru_cache(None)
def entry(path,arm,stamp):
    meta=read(path/'complete.json')
    if arm=='primary':assert meta['signature']==sha(work/'primary/protocol.json')
    else:
        hashes=read(path/'relations.json')
        if arm=='A2':
            assert hashes==read(work/'a2_compact_inter80_v1/interplan80/168c4e592f1b5984-s0/relations.json')
        else:assert hashes==dict(method='A6Top1',m2i=False,weights={'A6':sha(dest/'code/candidate.pt')})
        if arm=='A6' or path.parent.name!='interplan80':
            assert meta['signature']==sha(path.parents[1]/'code/SHA256SUMS')
    rec=extract(path,stamp)
    parquet,=(path/'metrics').rglob('no_ego_at_fault_collisions.parquet')
    df=pd.read_parquet(parquet)
    assert len(df)==1 and df.iloc[0].scenario_name==path.name
    r=df.iloc[0]
    for k in ['VRUs','vehicles','objects']:
        rec[k]=int(r['number_of_at_fault_collisions_with_'+k+'_stat_value'])
    assert sum(rec[k] for k in ['VRUs','vehicles','objects'])==r.number_of_all_at_fault_collisions_stat_value
    rec['fault']=int(r.number_of_all_at_fault_collisions_stat_value>0)
    return rec

def compare(b,frame,ref,name,n):
    pair=frame.dropna(subset=[ref+'_score',name+'_score']).copy()
    if not len(pair):return dict(n=0)
    old=lambda k:pair[ref+'_'+k]
    new=lambda k:pair[name+'_'+k]
    pair['delta']=new('score')-old('score')
    lost=(old('score')>0)&(new('score')==0)
    recovered=(old('score')==0)&(new('score')>0)
    pair['lost']=lost
    pair['recovered']=recovered
    pair['new_fault']=(new('fault')>old('fault'))
    pair['resolved_fault']=(new('fault')<old('fault'))
    pair['group']=pair.token.str.split('-').str[0] if b=='interplan80' else pair.log
    pair.sort_values('delta').to_csv(target/f'{b}_{name}_vs_{ref}.csv',index=False)
    avg=['score','no_ego_at_fault_collisions','time_to_collision_within_bound','ego_progress_along_expert_route','ego_is_comfortable','routing_and_prediction','elapsed']
    out=dict(n=len(pair),complete=len(pair)==n,delta=pair.delta.mean(),new_zero=int(lost.sum()),recovered=int(recovered.sum()),
        zero_transition_points=pair.delta[lost|recovered].sum()/len(pair),other_points=pair.delta[~(lost|recovered)].sum()/len(pair),
        new_fault=int(pair.new_fault.sum()),resolved_fault=int(pair.resolved_fault.sum()),
        groups=int(pair.group.nunique()))
    for arm in (ref,name):
        out[arm]={k:pair[arm+'_'+k].mean() for k in avg}
        out[arm].update({k:int(pair[arm+'_'+k].sum()) for k in ('VRUs','vehicles','objects','fault')})
    if len(pair)==n:
        groups=pair.groupby('group').delta.agg(['sum','count']).to_numpy()
        draw=groups[np.random.default_rng(3407).integers(len(groups),size=(10000,len(groups)))].sum(1)
        out['cluster_ci95']=np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist()
    return out

def main():
    result={}
    for b,n in panels.items():
        rows=[]
        data=read(here.parents[2]/'results/ve_hybrid'/b/'scenario_manifest.json')
        assert len(data)==len({r['token'] for r in data})==n
        for r in data:
            token=r['token']
            row=dict(token=token,log=r['log_name'])
            for arm,folder in paths(b).items():
                p=folder/b/token
                marker=p/'complete.json'
                if not marker.exists():continue
                rec=entry(p,arm,marker.stat().st_mtime_ns)
                assert rec['log']==row['log'] and rec['kind']==row.setdefault('kind',rec['kind'])
                row.update({arm+'_'+k:v for k,v in rec.items() if k not in ['log','kind']})
            rows.append(row)
        frame=pd.DataFrame(rows)
        for arm in paths(b):
            if arm+'_score' not in frame:frame[arm+'_score']=np.nan
        result[b]={name+'_vs_'+ref:compare(b,frame,ref,name,n) for ref,name in [('primary','A6'),('primary','A2'),('A2','A6')]}
        print(b,{k:(v['n'],round(v.get('delta',0),3)) for k,v in result[b].items()},flush=True)
    tmp=target/f'summary.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(target/'summary.json')
    return all(v.get('complete') for panel in result.values() for v in panel.values())

if __name__=='__main__':
    while not main() and '--watch' in sys.argv:
        if time.time()>int(os.getenv('SLURM_JOB_END_TIME','0'))-180:break
        time.sleep(120)
