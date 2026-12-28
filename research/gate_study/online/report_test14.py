"""Audit all three Test14-Hard runs against the frozen reactive manifest."""
import sys,time
from compare_planners import paths,entry,here,target,sha,read,pd,np,json,compare
panel='test14hard_reactive'
manifest=here.parents[2]/'results/ve_hybrid'/panel/'scenario_manifest.json'
cases=read(manifest)
assert len(cases)==len({x['token'] for x in cases})==272
runs=paths(panel)
out=target/'test14_final'
out.mkdir(exist_ok=True)

def verify(arm,folder,r):
    token=r['token']
    d=folder/panel/token
    assert not (d/'failure.txt').exists()
    marker=d/'complete.json'
    rec=entry(d,arm,marker.stat().st_mtime_ns)
    assert rec['log']==r['log_name'] and rec['kind']==r['scenario_type']
    assert rec['ticks']==r['iterations']-1 and 0<=rec['score']<=100.000001
    cmd=read(d/'command.json')
    for key in ['seed=3407','+simulation=closed_loop_reactive_agents','scenario_filter=test14-hard',
                'scenario_filter.scenario_tokens='+json.dumps([token])]:
        assert key in cmd,(token,key)
    runner=pd.read_parquet(d/'runner_report.parquet')
    assert len(runner)==1
    row=runner.iloc[0]
    assert row.succeeded and row.scenario_name==token and row.log_name==rec['log']
    rec['planner_ms']=float(row.compute_trajectory_runtimes_mean)*1000
    elapsed=[]
    for i,line in enumerate((d/'runtime.jsonl').open()):
        step=json.loads(line)
        assert step['iteration']==i and step['elapsed']>=0
        elapsed.append(step['elapsed']*1000)
    assert len(elapsed)==rec['ticks']
    for line in (d/'steps.jsonl').open():
        s=json.loads(line)
        assert 0<=s['selected']<s['candidates']==sum(s['counts'].values())
    return rec,elapsed

def audit(arm):
    folder=runs[arm]
    if arm!='primary':
        code=folder/'code'
        for line in (code/'SHA256SUMS').read_text().splitlines():
            signature,name=line.split()
            assert sha(code/name)==signature
    rows=[]
    times=[]
    for r in cases:
        rec,elapsed=verify(arm,folder,r)
        times.extend(elapsed)
        rows.append(dict(token=r['token'],parent=r['parent_log_id'],**rec))
    df=pd.DataFrame(rows)
    df.to_csv(out/(arm+'.csv'),index=False)
    assert df.token.nunique()==272 and df.kind.nunique()==14
    info=dict(scenes=len(df),ticks=int(df.ticks.sum()),score=df.score.mean(),zero=int((df.score==0).sum()),
              fault_scenarios=int(df.fault.sum()),planner_ms=df.planner_ms.mean(),elapsed_step_p95_ms=np.percentile(times,95),
              oom_retries=int(df.oom.sum()))
    print(arm,info,flush=True)
    return df,info

def report():
    status={'manifest_sha256':sha(manifest),'arms':{},'pairs':{}}
    frames=[]
    for arm in runs:
        df,info=audit(arm)
        status['arms'][arm]=info
        frame=df.set_index(['token','parent','log','kind']).add_prefix(arm+'_')
        frames.append(frame)
    all_rows=pd.concat(frames,axis=1).reset_index()
    assert len(all_rows)==272 and all_rows.token.nunique()==272
    assert abs(all_rows.primary_score.mean()-82.64602188184853)<1e-8
    for ref,name in [('primary','A2'),('primary','A6'),('A2','A6')]:
        key=name+'_vs_'+ref
        result=compare(panel,all_rows,ref,name,len(cases))
        delta=all_rows[name+'_score']-all_rows[ref+'_score']
        all_rows[key]=delta
        grouped=delta.groupby(all_rows.parent).agg(['sum','count']).to_numpy()
        draw=grouped[np.random.default_rng(3407).integers(len(grouped),size=(10000,len(grouped)))].sum(1)
        result.update(wins=int((delta>.01).sum()),losses=int((delta<-.01).sum()),ties=int((delta.abs()<=.01).sum()),
                      parent_logs=len(grouped),parent_ci95=np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist())
        status['pairs'][key]=result
    all_rows.to_csv(out/'scenarios.csv',index=False)
    by=all_rows.groupby('kind')
    cols=[arm+'_'+metric for metric in ['score','fault','time_to_collision_within_bound','routing_and_prediction','elapsed'] for arm in runs]
    table=by[cols+list(status['pairs'])].mean()
    table.insert(0,'scenarios',by.size())
    table.to_csv(out/'by_type.csv')
    (out/'summary.json').write_text(json.dumps(status,indent=2,allow_nan=False))
    print('All three arms verified.',flush=True)

if __name__=='__main__':
    if '--watch' in sys.argv:
        while True:
            counts={a:sum((p/panel/r['token']/'complete.json').exists() for r in cases) for a,p in runs.items()}
            print(time.ctime(),counts,flush=True)
            if min(counts.values())==272:break
            time.sleep(90)
    report()
