"""Verify the InterPlan manifest, compare archived runs and report paired outcomes."""
import hashlib
import json
import numpy as np
import pandas as pd
from paired import read,scenario,work,here,fields

folders={'P0':'primary','P1':'a2_compact_inter80_v1','P2':'risk_P2_six_v1','P3':'risk_P3_six_v1'}
tokens='168c4e592f1b5984-s0,2d62c3139aa95007-s0,5016a2a4ad1350d6-s1,7bc92573f75d5a4c-dhgrom,d480a5d2b0fe5fe6-dhgloc,feb82815b92a5512-dhgroa'.split(',')
manifest=read(here.parents[2]/'results/ve_hybrid/interplan80/scenario_manifest.json')
assert len(set(x['token'] for x in manifest))==80
dest=work/folders['P1']
protocol=work/'primary/protocol.json'
signature=hashlib.sha256(protocol.read_bytes()).hexdigest()
weights=work.parent/'WOMD_interaction/gate_study/residual_247'
expected={k:hashlib.sha256((weights/(k+'.pt')).read_bytes()).hexdigest() for k in ['rank','offset']}
base_cfg=read(protocol)['config']
assert read(here/'a2.json')==dict(base_cfg,name='all576_a2_all',fast_relation=False,a2_chunk=128)
for arm in ('P2','P3'):
    cfg=read(work/folders[arm]/'code/experiment.json')
    assert cfg==dict(base_cfg if arm=='P2' else read(here/'a2.json'),risk_arm=arm,late_weight=.05,
                     temperature=read(weights/'late_calibration.json')[arm]['selected']['temperature'])

def interval(pairs):
    # Resample groups of variants of a base scene. Preserve scenario weights.
    grouped=pairs.groupby('group').delta.agg(['sum','count']).to_numpy()
    draws=grouped[np.random.default_rng(3407).integers(len(grouped),size=(10000,len(grouped)))].sum(1)
    return np.quantile(draws[:,0]/draws[:,1],[.025,.975])

def load_arms():
    rows=[]
    for x in manifest:
        t=x['token']
        first={}
        for arm,folder in folders.items():
            if arm in ('P2','P3') and t not in tokens:continue
            path=work/folder/'interplan80'/t
            if not (path/'complete.json').exists():continue
            if arm=='P0':
                assert read(path/'complete.json')['signature']==signature
            rec,steps=scenario(path)
            if arm in ('P1','P3'):
                assert read(path/'relations.json')==dict(method='A2_all',m2i=False,weights=expected)
            else:
                assert read(path/'relations.json')==read(work/'primary/interplan80'/t/'relations.json')
            assert rec['log']==x['log_name']
            first[arm]=[(s['selected_id'],s['brake']) for s in steps]
            assert 'P0' in first
            ref='P1' if arm=='P3' else 'P0'
            rec['first_difference']=next((j for j,(v,w) in enumerate(zip(first.get(ref,[]),first[arm])) if v!=w),None)
            if arm in ('P2','P3'):
                risk=[s['late_risk'] for s in steps if s.get('late_risk') is not None]
                assert all(0<=r['risk_final']<=r['maximum']<=1 for r in risk)
                rec.update(risk_calls=len(risk),changes=sum(r['before']!=r['after'] for r in risk),
                           nonzero=sum(r['maximum']>0 for r in risk),
                           risk_reduced=sum(r['risk_before']>r['risk_after']+1e-6 for r in risk))
            rows.append(dict(arm=arm,group=x['base_token'],**rec))
    return pd.DataFrame(rows)

def diagnostics(pairs):
    g=pairs.groupby('group').delta.agg(['count','sum','mean']).sort_values('sum',ascending=False)
    lines=['','## 按基础场景检查收益集中度','',
           f'各基础场景等权的平均分变化为 {g["mean"].mean():+.3f}。逐组剔除只用于敏感性分析，主结果保留完整清单。',
           '','|基础场景|变体数|组内平均分变化|剔除此组后其余场景平均分变化|','|---|---|---|---|']
    for key,row in g.iterrows():
        rest=(pairs.delta.sum()-row["sum"])/(len(pairs)-row["count"])
        lines.append(f'|{key}|{int(row["count"])}|{row["mean"]:+.3f}|{rest:+.3f}|')
    lines+=['','## 按场景类型拆分','','|类型|数量|平均分变化|无自车责任碰撞通过数变化|TTC 通过数变化|舒适性通过数变化|',
           '|---|---|---|---|---|---|']
    for kind,g in pairs.groupby('kind'):
        counts=[g[k+'_delta'].sum()/100 for k in (fields[1],fields[2],fields[4])]
        lines.append(f'|{kind}|{len(g)}|{g.delta.mean():+.3f}|'+'|'.join(f'{v:+.0f}' for v in counts)+'|')
    lines+=['','## 指标变化明细','']
    for title,k in zip(['无自车责任碰撞','TTC','舒适性','有效前进','可行驶区域','行驶方向'],
                       [fields[i] for i in (1,2,4,5,6,7)]):
        for direction,sign in [('改善',1),('退化',-1)]:
            names=pairs.index[pairs[k+'_delta']*sign>1e-6]
            if len(names):lines.append(f'- {title}{direction} {len(names)} 例，'+ '、'.join(names))
    lines+=['','### 舒适性变化时的纵向加加速度','',
            '按评测器时序统计量取绝对峰值，单位 m/s³。nuPlan 的纵向加加速度阈值为 4.13。其他舒适性条件仍可能触发。','',
            '|场景|P0 峰值|P1 峰值|舒适性变化|','|---|---|---|---|']
    for t in pairs.index[pairs.ego_is_comfortable_delta!=0]:
        peaks=[]
        for arm in ('P0','P1'):
            path=work/folders[arm]/'interplan80'/t/'metrics/ego_lon_jerk.parquet'
            row=pd.read_parquet(path).iloc[0]
            peaks.append(max(abs(row.min_ego_lon_jerk_stat_value),abs(row.max_ego_lon_jerk_stat_value)))
        lines.append(f'|{t}|{peaks[0]:.3f}|{peaks[1]:.3f}|{pairs.loc[t,"ego_is_comfortable_delta"]:+.0f}|')
    lines+=['','## 事后复跑','','选取三个零分恢复案例和两个 TTC 退化案例。复跑只检查可重复性，不加入主结果。差异步数逐步比较候选 ID 和制动标志，包含长度差。最小 TTC 来自评测器，∞ 表示观测窗口内无有限值。',
            '','|场景|组别|原分数|复跑分数|原最小 TTC 秒|复跑最小 TTC 秒|差异步数|','|---|---|---|---|---|---|---|']
    first=('2d62c3139aa95007-s10','2d62c3139aa95007-s12')
    for t in first+('71f182558ee95100-s9','71f182558ee95100-s0','2d62c3139aa95007-s9'):
        dirs=('repeat_erd_two_v2','a2_compact_repeat_two') if t in first else ('repeat_erd_three','a2_compact_repeat_three')
        for arm,folder in zip(('P0','P1'),dirs):
            original=work/folders[arm]/'interplan80'/t
            repeat=work/folder/'interplan80'/t
            if not (repeat/'complete.json').exists():continue
            assert read(original/'relations.json')==read(repeat/'relations.json')
            a,b=[scenario(d) for d in (original,repeat)]
            def actions(data):
                return [(s['selected_id'],s['brake']) for s in data[1]]
            diff=sum(i!=j for i,j in zip(actions(a),actions(b)))+abs(len(a[1])-len(b[1]))
            def minimum(path):
                v=pd.read_parquet(path/'metrics/time_to_collision_within_bound.parquet').min_time_to_collision_stat_value.iloc[0]
                return '∞' if np.isinf(v) else f'{v:.2f}'
            lines.append(f"|{t}|{arm}|{a[0]['score']:.5f}|{b[0]['score']:.5f}|{minimum(original)}|{minimum(repeat)}|{diff}|")
    return lines

def run():
    df=load_arms()
    df.to_csv(dest/'arms.csv',index=False)
    print('coverage',df.arm.value_counts().to_dict())
    arms={arm:g.set_index('token') for arm,g in df.groupby('arm')}
    if 'P1' not in arms:return
    cur=arms['P1']
    base=arms['P0'].loc[cur.index]
    assert (base.kind==cur.kind).all()
    pairs=cur[['group','log','kind','first_difference']].copy()
    pairs['baseline']=base.score
    pairs['compact']=cur.score
    pairs['delta']=cur.score-base.score
    for k in fields[1:]+['elapsed','elapsed_p95','routing_and_prediction','routing_and_prediction_p95','conditional_erd','postprocessing']:
        pairs[k+'_delta']=cur[k]-base[k]
    pairs=pairs.sort_values('delta')
    pairs.to_csv(dest/'paired_inter80.csv')
    print('matched',len(pairs),'score',base.score.mean(),cur.score.mean(),'elapsed',base.elapsed.mean(),cur.elapsed.mean())
    print(pairs[['kind','baseline','compact','delta']].head(4))
    if len(pairs)<80:return
    lo,hi=interval(pairs)
    names=['总分','无自车责任碰撞','TTC 合规','路线进度','舒适性','有效前进','可行驶区域合规','行驶方向合规','限速合规',
           '关系判断与条件预测含后处理 ms','条件预测调用 ms','后处理估计 ms','规划均值 ms','场景 P95 均值 ms']
    cols=fields+['routing_and_prediction','conditional_erd','postprocessing','elapsed','elapsed_p95']
    names+=['关系与条件预测含后处理场景 P95 均值 ms','候选生成含跟踪 ms','CV 评分 ms','NDPNet ms','条件评分阶段 ms']
    cols+=['routing_and_prediction_p95','generation','cv_scoring','ndp','scoring']
    lines=['# InterPlan 80 配对验证','',
        f'种子 3407。80 个清单场景，来自 {pairs.group.nunique()} 个基础场景。基线 {int(base.ticks.sum())} 步，压缩 A2 {int(cur.ticks.sum())} 步。每个场景等权，保留所有零分。分数及合规率按 0–100 计。',
        '', '|指标|M2I + ERD-6|A2_all 压缩版|变化|','|---|---|---|---|']
    for title,k in zip(names,cols):
        a,b=base[k].mean(),cur[k].mean()
        lines.append(f'|{title}|{a:.3f}|{b:.3f}|{b-a:+.3f}|')
    lines+=['',f'按 0.01 分为阈值，上升 {(pairs.delta>.01).sum()} 个，下降 {(pairs.delta<-.01).sum()} 个，其余 {(pairs.delta.abs()<=.01).sum()} 个。新增零分 {((base.score>0)&(cur.score==0)).sum()} 个，恢复 {((base.score==0)&(cur.score>0)).sum()} 个。按基础场景重采样 10,000 次的配对均分差 95% 区间为 [{lo:.3f}, {hi:.3f}]。基础场景较少，同一记录还可能包含不同基础场景。',
        '', '原基线取自历史 primary 记录。两组均使用 4 秒主评分、额外 0.9 秒 TTC。A2 使用十个进程并与少量风险实验共享 GH200。时延包括首帧，受系统负载和闭环轨迹差异影响。场景 P95 均值并非所有步骤的合并 P95。',
        '', '## 主要差异','','|场景|场景类型|基线|A2|变化|无责任碰撞变化|TTC 变化|进度变化|','|---|---|---|---|---|---|---|---|']
    for t,x in pairs.iterrows():
        if abs(x.delta)>.01 or x.no_ego_at_fault_collisions_delta or x.time_to_collision_within_bound_delta:
            lines.append(f'|{t}|{x.kind}|{x.baseline:.2f}|{x.compact:.2f}|{x.delta:+.2f}|{x.no_ego_at_fault_collisions_delta:+.1f}|{x.time_to_collision_within_bound_delta:+.1f}|{x.ego_progress_along_expert_route_delta:+.2f}|')
    lines+=['',f'原基线记录 {int(base.oom.sum())} 次显存不足重试，A2 记录 {int(cur.oom.sum())} 次。各阶段计时存在包含关系。']
    lines+=diagnostics(pairs)
    if all(k in arms and set(arms[k].index)==set(tokens) for k in ['P2','P3']):
        lines+=['','## 六场景远期风险对照','','从不同基础场景选择目标数量较多的变体。P0 和 P2 使用 M2I + ERD-6，P1 和 P3 使用压缩 A2。P2、P3 分别在对应基线上加入最高 5% 的远期评分折减。改变次数指加入风险后、安全后处理前的最高分候选变化次数。','',
                '|组别|分数|无责任碰撞|TTC 合规|进度|舒适性|改变次数|总步数|','|---|---|---|---|---|---|---|---|']
        for k in folders:
            a=arms[k].loc[tokens]
            lines.append(f'|{k}|'+'|'.join(f'{a[j].mean():.3f}' for j in fields[:5])+f'|{int(a.changes.sum()) if k in ("P2","P3") else "—"}|{int(a.ticks.sum())}|')
        lines+=['','|组别|风险调用步数|有非零风险步数|关系与预测含后处理 ms|规划均值 ms|','|---|---|---|---|---|']
        for k in folders:
            a=arms[k].loc[tokens]
            cnt=[str(int(a[j].sum())) if k in ('P2','P3') else '—' for j in ('risk_calls','nonzero')]
            lines.append(f'|{k}|{cnt[0]}|{cnt[1]}|{a.routing_and_prediction.mean():.2f}|{a.elapsed.mean():.2f}|')
        lines+=['','|场景|P0|P1|P2|P3|P2 − P0|P3 − P1|','|---|---|---|---|---|---|---|']
        for key in tokens:
            a,b,c,d=[arms[k].loc[key,'score'] for k in folders]
            lines.append(f'|{key}|{a:.3f}|{b:.3f}|{c:.3f}|{d:.3f}|{c-a:+.3f}|{d-b:+.3f}|')
    lines+=['','[场景配对数据](../../../../A576work/a2_compact_inter80_v1/paired_inter80.csv) · [各组场景数据](../../../../A576work/a2_compact_inter80_v1/arms.csv)']
    (here/'INTERPLAN80.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
