"""Paired scene bootstrap on cached held-out predictions."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
path=here.parents[2]/'WOMD_interaction/gate_study/residual_247'
data=np.load(path/'heldout_errors.npz')
results=json.loads((path/'heldout.json').read_text())
lines=['# A2_all 与 NDPNet 在 WOMD_interaction 测试集的配对比较','',
       '冻结 residual_247 权重。遍历 31,500 个测试场景，1,380 个没有当前有效交互目标，剩下 30,120 个场景共 41,060 个交互目标。使用记录的自车未来轨迹。原生预测与历史 micro 和三类分项的 12 项标准指标均核对通过，均值差小于 0.00001 米，分母相同。训练、验证、测试场景 ID 无交集，预训练主干与此自定义切分可能有重叠。','',
       '误差单位为米，降低率为正表示改善。Top-1 选概率最高的模态，min 指六模态最小误差。区间按场景配对有放回重采样 2,000 次，取降低率的 2.5% 和 97.5% 分位点，未校正多重比较。窗口 ADE 只计算该时间段内有效帧。']
for group,label in zip(['micro','class_1','class_2','class_3'],['全部交互目标','车辆','行人','骑行者']):
    m=data['types']>0 if group=='micro' else data['types']==int(group[-1])
    ids,idx=np.unique(data['scene'][m],return_inverse=True)
    sums=np.zeros((len(ids),28))
    np.add.at(sums,idx,np.nan_to_num(np.hstack([data[k][m] for k in ('baseline','a2')])))
    rng=np.random.default_rng(3407)
    draws=[]
    for _ in range(40):
        weights=np.stack([np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids)) for _ in range(50)])
        vals=weights@sums
        draws.append(100*(1-vals[:,14:]/vals[:,:14]))
    bounds=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    lines+=['','## '+label,'','|指标|目标数|NDPNet|A2_all|降低率 %|95% 区间 %|','|---|---|---|---|---|---|']
    for i,(name,r) in enumerate(results[group].items()):
        lines.append(f"|{name}|{r['count']}|{r['native']:.5f}|{r['a2']:.5f}|{r['reduction']:+.2f}|[{bounds[0,i]:.2f}, {bounds[1,i]:.2f}]|")
lines+=['','复现时沿用 [训练环境](README.md)，依次运行 heldout.py 和 heldout_report.py。权重哈希与结果见 [原始数据](../../../WOMD_interaction/gate_study/residual_247/heldout.json)。']
(here/'HELDOUT.md').write_text('\n'.join(lines)+'\n')
