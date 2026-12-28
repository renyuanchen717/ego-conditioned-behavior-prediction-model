"""Paired local All-576 evaluation. Never impute unfinished scenes."""
from paired import read,work,here,fields,pd,np,hashlib,json
import sys,time,os,fcntl
from functools import lru_cache

@lru_cache(None)
def extract(d,stamp):
    meta=read(d/'complete.json')
    file,=(d/'aggregator_metric').glob('*.parquet')
    df=pd.read_parquet(file)
    row=df.loc[df.scenario==d.name]
    assert len(row)==1 and meta['token']==d.name
    r=row.iloc[0]
    assert abs(float(r.score)-meta['score'])<1e-8
    t=[json.loads(l) for l in (d/'runtime.jsonl').open()]
    steps=[json.loads(l) for l in (d/'steps.jsonl').open()]
    assert len(t)==len(steps)==meta['ticks']
    assert all(s['iteration']==i and s['counts'].get('vec',0)==(576 if s['branch']=='normal' else 0)
               for i,s in enumerate(steps))
    # Planner omits timing for skipped stages, including entire zero-target scenarios.
    return dict(log=r.log_name,kind=r.scenario_type,ticks=len(t),brakes=sum(s['brake'] for s in steps),
                oom=sum(s['oom_retries'] for s in steps),elapsed=1000*np.mean([x['elapsed'] for x in t]),
                routing_and_prediction=1000*np.mean([x.get('relation',0)+x.get('conditional_inference',0) for x in t]),
                **{k:float(r[k])*100 for k in fields})
dest=work/'joint_compact_a6_full1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def summary():
    protocol=work/'primary/protocol.json'
    old=sha(protocol)
    new=sha(dest/'code/SHA256SUMS')
    assert read(dest/'code/joint.json')==dict(read(protocol)['config'],name='all576_a6',fast_relation=False,a2_chunk=576)
    expected=dict(method='A6Top1',m2i=False,weights={'A6':sha(dest/'code/candidate.pt')})
    assert expected['weights']['A6']==sha(work.parent/'WOMD_interaction/gate_study/a6_v1/candidate.pt')
    status={}
    for b,n in [('interplan80',80),('test14hard_reactive',272)]:
        manifest=read(here.parents[2]/'results/ve_hybrid'/b/'scenario_manifest.json')
        assert len(manifest)==len({r['token'] for r in manifest})==n
        rows=[]
        failed=[]
        for x in manifest:
            token=x['token']
            d=dest/b/token
            base=work/'primary'/b/token
            assert read(base/'complete.json')['signature']==old
            if (d/'failure.txt').exists():failed.append(token)
            if not (d/'complete.json').exists():continue
            assert read(d/'complete.json')['signature']==new and read(d/'relations.json')==expected
            a=extract(base,(base/"complete.json").stat().st_mtime_ns)
            c=extract(d,(d/"complete.json").stat().st_mtime_ns)
            assert a['log']==c['log']==x['log_name'] and a['kind']==c['kind']
            rows.append(dict(token=token,log=a['log'],kind=a['kind'],delta=c['score']-a['score'],
                **{p+'_'+k:r[k] for p,r in [('primary',a),('A6',c)] for k in fields+['ticks','oom','brakes','elapsed','routing_and_prediction']}))
        st=status[b]=dict(total=n,paired=len(rows),failed=failed,complete=len(rows)==n and not failed)
        if not rows:continue
        df=pd.DataFrame(rows)
        df.to_csv(dest/(b+'_pairs.csv'),index=False)
        st.update(wins=int((df.delta>.01).sum()),losses=int((df.delta< -.01).sum()),
                  new_zero=int(((df.A6_score==0)&(df.primary_score>0)).sum()),
                  recovered=int(((df.A6_score>0)&(df.primary_score==0)).sum()),
                  delta_points=float(df.delta.mean()),paired_means=df.mean(numeric_only=True).dropna().to_dict())
        if st['complete']:
            groups=df.groupby('log').delta.agg(['sum','count']).to_numpy()
            draw=groups[np.random.default_rng(3407).integers(len(groups),size=(10000,len(groups)))].sum(1)
            st['log_cluster_ci95']=np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist()
            df.groupby('kind').delta.agg(['mean','size']).to_csv(dest/(b+'_types.csv'))
    temp=dest/f'paired.{os.getpid()}.tmp'
    temp.write_text(json.dumps(status,indent=2,allow_nan=False))
    temp.replace(dest/'paired.json')
    for k,v in status.items():print(k,v['paired'],len(v['failed']),v.get('delta_points'),flush=True)
    return sum(v['paired']+len(v['failed']) for v in status.values())

if __name__=='__main__':
    if '--watch' in sys.argv:
        with (dest/'scheduler.lock').open('r') as fp:
            while True:
                try:fcntl.flock(fp,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:
                    summary()
                    time.sleep(90)
                else:break
    summary()
