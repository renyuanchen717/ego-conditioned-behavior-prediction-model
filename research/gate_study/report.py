"""Summarize frozen validation runs and bootstrap absolute and relative differences."""
import json
import torch
from audit import load,out

base=out/'independent_247'
new=out/'residual_247'
indices=[0,4,12,8,9,13,10,11]
metrics=['ADE3','ADE5','ADE3_5','ADE8','FDE8','ADE5_8','minADE8','minFDE8']

def routed(e,g):
    return torch.where(g[:,None],e[:,1],e[:,0])[:,indices]

def bootstrap():
    d=load(base/'paired.pt')
    g=d['gates']
    rows={k:routed(d['err'],g[k]) for k in ['G0','G2','G4','G5','relation','G4_0.6','G5_0.5','G5_0.6']}
    for k in ('A1','A2'):
        e=load(new/f'{k}_errors.pt')
        rows[k+'_all']=e[:,1,indices]
        for gate in ('G2','G5'):
            rows[k+'_'+gate]=routed(e,g[gate])
    labels=list(rows)
    result={}
    torch.manual_seed(3407)
    for name,m in [('all',torch.ones_like(d['reactor'])),('reactors',d['reactor']),
                   ('background',~d['reactor']),('late_proxy',d['late'])]:
        scenes,ids=d['scene'][m].unique(return_inverse=True)
        v=d['valid'][m]
        valid=torch.stack([v[:,:30].any(1),v[:,:50].any(1),v[:,30:50].any(1),v.any(1),v[:,79],
                           v[:,50:].any(1),v.any(1),v[:,79]],1)
        matrix=torch.cat([valid]+[valid*x[m] for x in rows.values()],1).double().cuda()
        sums=matrix.new_zeros(len(scenes),matrix.shape[1]).index_add_(0,ids.cuda(),matrix)
        draws=[]
        for _ in range(40):
            idx=torch.randint(len(scenes),(50,len(scenes)),device='cuda')
            counts=torch.zeros_like(idx,dtype=torch.double).scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.double))
            den,*num=(counts@sums).split(len(metrics),1)
            draws.append(torch.stack([x/den for x in num],1))
        draws=torch.cat(draws)
        ref=draws[:,labels.index('G2'):labels.index('G2')+1]
        ratio=draws/ref-1
        q=(draws-ref).quantile(matrix.new_tensor([.025,.975]),dim=0).cpu()
        upper=ratio.quantile(.95,dim=0).cpu()
        primary=ratio[:,:,:2].mean(-1).quantile(matrix.new_tensor([.025,.975]),dim=0).cpu()
        result[name]={}
        for i,k in enumerate(labels):
            avg=(rows[k][m].double()*valid).sum(0)/valid.sum(0)
            result[name][k]=dict(mean=dict(zip(metrics,avg.tolist())),
                primary_relative_ci=primary[:,i].tolist(),
                difference_ci={key:q[:,i,j].tolist() for j,key in enumerate(metrics)},
                relative_upper95=dict(zip(metrics,upper[i].tolist())),
                long_noninferior=bool((upper[i,3:]<=.01).all()))
    (new/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

def markdown(result):
    gates=json.loads((base/'results.json').read_text())
    counts=gates['counts']
    lines=['# 独立训练与验证结果','',
           f"训练清单中有效场景 {counts['training_scenes']:,} 个，提取 {counts['training']:,} 个目标。验证包含 {counts['validation_scenes']:,} 个不同场景、{counts['validation']:,} 个目标。训练和验证场景 ID 无重叠。历史完整性与 M2I 支持范围差异 {counts['support_mismatch']} 个目标。",
           '', 'G0 是原生 NDPNet，G2 是现有 M2I + ERD-6。G4 只使用历史相关特征，G5 加入计划几何，relation 使用同样输入学习交互标签。A1 只修正模态排序，A2 在此基础上增加八个轨迹残差控制点。A1 和 A2 后的 all 表示对全部配对目标应用该头，G2 和 G5 表示沿用对应路由。G4 和 G5 后的数字为激活预算。', '',
           '误差单位为米。主指标是 3 秒和 5 秒 ADE 相对 G2 的变化率均值，列出按场景 2,000 次配对重采样的 95% 区间。长期非劣要求后五列误差的单侧相对 95% 上界均不超过 1%，单独判断每个子集。这里没有测量长期冲突漏检或闭环安全。','']
    for group,title in [('reactors','交互目标'),('background','近邻背景'),('all','混合样本'),('late_proxy','远期几何代理子集')]:
        lines+=['## '+title,'','|方案|激活数|'+'|'.join(metrics)+'|主指标区间 %|长期非劣|','|'+'---|'*12]
        for k,r in result[group].items():
            key=k.split('_')[-1] if k.startswith('A') else k
            a=gates[group]['G0']['n'] if key=='all' else gates[group][key]['active']
            lo,hi=r['primary_relative_ci']
            passed='是' if r['long_noninferior'] else '否'
            lines.append(f'|{k}|{a}|'+'|'.join(f'{x:.4f}' for x in r['mean'].values())+f'|[{lo*100:.2f}, {hi*100:.2f}]|{passed}|')
        lines.append('')
    lines+=['## 路由预算扫描','','预算是训练校准子集中历史完整目标的激活分位，实际验证激活数随分布变化。每行按混合样本统计激活数，按交互目标统计误差。','','|方案|预算|实际激活数|ADE3|ADE5|ADE8|FDE8|','|---|---|---|---|---|---|---|']
    for kind in ('G4','G5','relation'):
        for rate in (.3,.5,.6,.7,.8,.9):
            k=kind if rate==.7 else kind+'_'+str(rate)
            a=gates['all'][k]['active']
            lines.append(f'|{kind}|{rate}|{a}|'+'|'.join(f"{gates['reactors'][k][j]:.4f}" for j in ['ADE3','ADE5','ADE8','FDE8'])+'|')
    lines+=['','## 推理计时','','单张 GH200，同场景固定输入，毫秒中位数。ERD-6 复用场景上下文，分块 16。A1、A2 包括计划特征和 G5。A2_all 对所有目标使用残差头，并省略 Gate。计时不含 NDPNet、M2I、传输和规划。使用真实场景与扰动计划，三个场景不足以推断全链路加速。','','|场景|目标数|计划数|ERD-6|A1|A2|A2_all|','|---|---|---|---|---|---|---|']
    for row in json.loads((new/'timing.json').read_text()):
        for count,t in row['ms'].items():
            lines.append(f"|{row['scene']}|{row['targets']}|{count}|"+'|'.join(f"{t[k]['median']:.2f}" for k in ['ERD6','A1','A2','A2_all'])+'|')
    lines+=['','[实验方法及限制](README.md) · [逐指标区间](../../../WOMD_interaction/gate_study/residual_247/comparison.json) · [路由明细](../../../WOMD_interaction/gate_study/independent_247/results.json)']
    from pathlib import Path
    Path(__file__).with_name('INDEPENDENT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':markdown(bootstrap())
