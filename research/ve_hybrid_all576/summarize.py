from pathlib import Path
import json,os,hashlib
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
repo=Path(os.environ['ECP_ROOT'])
root=Path(os.environ['VE_WORK'])
out=root/'primary'
metrics=['score','drivable_area_compliance','driving_direction_compliance','ego_is_comfortable','ego_is_making_progress','ego_progress_along_expert_route','no_ego_at_fault_collisions','speed_limit_compliance','time_to_collision_within_bound','ego_lane_change','lane_changes_to_goal','ego_sorts_stopped_vehicle','ego_sorts_construction_zone','ego_sorts_jaywalking_pedestrian']
expected=json.loads((root.parent/'WOMD_interaction/test_m2i_vp_vc/metrics.json').read_text())['weights_sha256']
for b,n,base in [('interplan80',80,73.7193),('test14hard_reactive',272,83.73441401647912)]:
    target=out/b
    rows=json.loads((repo/'results/ve_hybrid'/b/'scenario_manifest.json').read_text())
    data=[]
    counts=np.zeros((3,3),int)
    for r in rows:
        t=r['token']
        d=target/t
        if not (d/'complete.json').exists():continue
        hashes=json.loads((d/'relations.json').read_text())
        assert hashes['2']==expected['pair_vp'] and hashes['3']==expected['pair_vc']
        metric,=(d/'aggregator_metric').glob('*.parquet')
        frame=pd.read_parquet(metric)
        sel=frame[frame.scenario==t]
        assert len(sel)==1
        x=sel.iloc[0]
        assert x.log_name==r['log_name'] and 0<=x.score<=1
        runner=pd.read_parquet(d/'runner_report.parquet')
        assert len(runner)==1 and runner.succeeded.all()
        data.append(dict(scenario=t,log_name=x.log_name,scenario_type=x.scenario_type,planning_s=runner.iloc[0].compute_trajectory_runtimes_mean,**{k:100*x[k] for k in metrics if k in x and pd.notna(x[k])}))
        if (d/'routing.jsonl').exists():
            for line in (d/'routing.jsonl').read_text().splitlines():
                for k,v in json.loads(line).items():counts[int(k)-1]+=v
    if not data:continue
    df=pd.DataFrame(data)
    assert df.scenario.is_unique
    if b.startswith('test'):
        ref=pd.read_csv(repo/'results/ve_hybrid/test14_frozen/multi-per-scenario.csv',dtype={'scenario':str}).set_index('scenario')
        df['published']=df.scenario.map(ref.score)
        assert df.published.notna().all()
        df['delta']=df.score-df.published
    df.to_csv(target/'scenarios.csv',index=False)
    df.groupby('scenario_type').score.agg(['size','mean']).to_csv(target/'by_type.csv')
    summary=dict(coverage=len(data),total=n,complete=len(data)==n,published_score=base,delta_points=df.score.mean()-base if len(data)==n else None,zero=int((df.score==0).sum()),metrics_percent={k:df[k].mean() for k in metrics if k in df and df[k].count()},metric_counts={k:int(df[k].count()) for k in metrics if k in df},routing_target_classified_active=dict(zip(['VV','VP','VC'],counts.tolist())),mean_planning_seconds=df.planning_s.mean())
    print(b,summary)
    (target/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
