"""Summarize the unchanged ten-scenario All-576 panel against archived primary results."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
work=here.parents[3]/'A576work'
fields=['score','no_ego_at_fault_collisions','time_to_collision_within_bound','ego_progress_along_expert_route',
        'ego_is_comfortable','ego_is_making_progress','drivable_area_compliance','driving_direction_compliance','speed_limit_compliance']
def read(path):
    return json.loads(path.read_text())

def scenario(d):
    meta=read(d/'complete.json')
    assert meta['token']==d.name
    file,=(d/'aggregator_metric').glob('*.parquet')
    df=pd.read_parquet(file)
    row=df.loc[df.scenario==d.name]
    assert len(row)==1 and abs(float(row.score.iloc[0])-meta['score'])<1e-8
    r=row.iloc[0]
    steps=[json.loads(l) for l in (d/'steps.jsonl').open()]
    times=pd.read_json(d/'runtime.jsonl',lines=True)
    assert len(steps)==len(times)==meta['ticks']
    assert all(s['iteration']==i and 0<=s['selected']<s['candidates'] for i,s in enumerate(steps))
    assert all(s['counts'].get('vec',0)==(576 if s['branch']=='normal' else 0) for s in steps)
    result=dict(token=d.name,benchmark=d.parent.name,log=r.log_name,kind=r.scenario_type,
                ticks=len(steps),brakes=sum(s['brake'] for s in steps),oom=sum(s['oom_retries'] for s in steps))
    result.update({k:float(r[k])*100 for k in fields})
    for k in ('ego_sorts_stopped_vehicle','lane_changes_to_goal','ego_sorts_construction_zone','ego_sorts_jaywalking_pedestrian'):
        if k in r and pd.notna(r[k]):result[k]=float(r[k])*100
    times['routing_and_prediction']=times.relation+times.conditional_inference
    times['postprocessing']=times.conditional_inference-times.conditional_erd
    for k in ('elapsed','relation','conditional_erd','conditional_inference','routing_and_prediction','postprocessing','cv_scoring','ndp','generation','scoring'):
        result[k]=float(times[k].mean()*1000)
        result[k+'_p95']=float(times[k].quantile(.95)*1000)
    return result,steps

def main(run):
    dest=work/run
    protocol=work/'primary/protocol.json'
    signature=hashlib.sha256(protocol.read_bytes()).hexdigest()
    original=read(protocol)['config']
    assert read(here/'a2.json')==dict(original,name='all576_a2_all',fast_relation=False,a2_chunk=128)
    weights=work.parent/'WOMD_interaction/gate_study/residual_247'
    expected={k:hashlib.sha256((weights/(k+'.pt')).read_bytes()).hexdigest() for k in ['rank','offset']}
    rows=[]
    for p in sorted((work/'panel').glob('*/*/prefix.ok')):
        key=p.parent.relative_to(work/'panel')
        if not (dest/key/'complete.json').exists():
            print('pending',key)
            continue
        base,a=scenario(work/'primary'/key)
        new,b=scenario(dest/key)
        assert base['log']==new['log'] and base['kind']==new['kind']
        assert read(work/'primary'/key/'complete.json')['signature']==signature
        assert read(dest/key/'relations.json')==dict(method='A2_all',m2i=False,weights=expected)
        first=next((i for i,(s,t) in enumerate(zip(a,b)) if
                   (s['selected_id'],s['brake'])!=(t['selected_id'],t['brake'])),None)
        for label,r in [('base',base),('a2',new)]:
            rows.append(dict(arm=label,first_selection_difference=first,**r))
        print(key,round(base['score'],3),round(new['score'],3),first)
    if not rows:
        return
    df=pd.DataFrame(rows)
    df.to_csv(dest/'paired.csv',index=False)
    if len(rows)!=20:
        return
    old=df[df.arm=='base'].set_index('token')
    new=df[df.arm=='a2'].set_index('token')
    assert old.index.equals(new.index)
    delta=new.score-old.score
    print('up, down, stable',sum(delta>.01),sum(delta<-.01),sum(abs(delta)<=.01))
    print(df.groupby(['benchmark','arm'])[fields+['elapsed','routing_and_prediction']].mean().to_string())
    print(df.groupby('arm')[['elapsed','elapsed_p95','conditional_erd','routing_and_prediction','postprocessing','cv_scoring','ndp','generation','scoring']].mean().to_string())
    lines=['# All-576 闭环诊断','',
        '固定既有十场景检查集，使用官方逐场景分数乘以 100。两组均为种子 3407、4 秒主评分、额外 0.9 秒 TTC 前瞻和相同候选生成配置。基线来自原 primary 存档。A2_all 使用单卡最多五路并发，调度与系统负载并非严格配对。此子集不能代表完整基准。','',
        '|基准|场景|原分数|A2 分数|变化|责任碰撞合规|TTC 合规|进度|首次选择编号或制动分歧步|',
        '|---|---|---|---|---|---|---|---|---|']
    for key,x in new.iterrows():
        y=old.loc[key]
        values='|'.join(f'{y[k]:.1f} → {x[k]:.1f}' for k in fields[1:4])
        first='无' if pd.isna(x.first_selection_difference) else str(int(x.first_selection_difference))
        lines.append(f'|{x.benchmark}|{key}|{y.score:.3f}|{x.score:.3f}|{delta[key]:+.3f}|{values}|{first}|')
    lines+=['','首次分歧按零起始步骤比较 selected_id 和制动标志。相同编号不保证几何相同。','',
            '## 场景等权均值','','|分组|方案|场景|步数|分数|规划 ms|场景 P95 均值 ms|关系与预测含后处理 ms|后处理 ms|','|---|---|---|---|---|---|---|---|---|']
    for label,part in [*df.groupby('benchmark'),('全部',df)]:
        for arm in ['base','a2']:
            h=part[part.arm==arm]
            lines.append(f'|{label}|{arm}|{len(h)}|{h.ticks.sum()}|{h.score.mean():.3f}|{h.elapsed.mean():.1f}|{h.elapsed_p95.mean():.1f}|{h.routing_and_prediction.mean():.1f}|{h.postprocessing.mean():.1f}|')
    lines+=['','场景耗时包含首帧。后处理用 conditional_inference 减 conditional_erd 估计，包含坐标转换、航向恢复和同步等。运行时差异还会受到闭环轨迹和环境负载影响。','',f'[逐场景数据](../../../../A576work/{run}/paired.csv)']
    (here/'CLOSED_LOOP.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main(sys.argv[1])
