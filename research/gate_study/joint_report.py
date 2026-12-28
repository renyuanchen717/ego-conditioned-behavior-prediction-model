import json,os
from pathlib import Path
root=Path(os.environ['RAD_OUTPUT'])/'gate_study/joint_v1'
def get(k):return json.loads((root/(k+'.json')).read_text())
t,v,ci,timing=get('test'),get('val'),get('intervals'),get('bench')
lines=['# 共享解码器与七类条件候选，最终输出六条轨迹','',
'本地 WOMD_interaction 的训练场景含交互对象，训练同时包含近邻背景目标。沿用 A2 的场景留出。冻结 NDPNet，训练两个联合预测模态分数与轨迹残差的对照模型，以及一个独立的条件生成分支。均使用种子 3407、AdamW、2048 批量、28 轮。共享解码器用 506401 个目标，按修正后轨迹选择监督模态，同时监督当前首选轨迹，比较权重 0.20 和 0.04。类别分支用 483409 个完整目标，按真实运动形态分别监督七条绝对轨迹，稀有类别回归损失加权。训练均使用 0–3、3–5、5–8 秒权重 0.30、0.35、0.35，另加 0.10 倍端点误差。','',
'## 验证选型','',
'在 41609 个验证交互目标上选型。38352 个完整目标用于行为覆盖。权重 0.20 的共享解码器在近中期和远期 Top-1 上更好。保留首选轨迹。仅当同类更高分近邻存在、八个时点的位置差均方根不超过 3 m、旧轨迹概率低于 10% 时允许替换一条轨迹。新轨迹要提供未覆盖的运动类别，生成分支对应类别 softmax 至少 0.08。选取分数最高的合格候选，沿用被替换位置的概率。该分数未校准，不能用作碰撞概率。','',
'|方案|ADE3|ADE5|ADE8|minADE3|minFDE8|行为命中|行为与几何同时命中|','|---|---|---|---|---|---|---|---|']
for key in ['A2','diversity','joint','joint_3.0','gate_2.0_0.08','gate_3.0_0.08','gate_5.0_0.08']:
    x=v[key]['reactor']
    lines.append(f'|{key}|'+''.join(f'{x[k]:.5f}|' for k in ['ADE3','ADE5','ADE8','minADE3','minFDE8'])+f' {x["covered"]}|{x["joint"]}|')
lines+=['','diversity 和 joint 是两组首选监督权重。joint_3.0 不加新类别分数下限。gate 各行依次给出距离和分数阈值。5 m 覆盖更多行为，3 m 的联合命中更高，短时 minADE 更好，故固定 3 m、0.08 进入测试。','',
'## 固定模型的测试结果','','遍历 31500 个场景，30120 个有效场景、41060 个交互目标。核对 A2 缓存的场景、目标、类型、真值及有效掩码。使用真实自车未来，无法验证任意反事实响应。该自定义测试集已用于前期失败诊断，仍需新留出数据。误差单位米，正降低率代表改善。按场景 ID 配对重采样 2000 次，区间未校正多重比较和选模影响。','',
'|指标|A2_all|共享解码器和条件候选|降低率 %|95% 区间 %|','|---|---|---|---|---|']
for k,(b,a) in t['all'].items():
    r,l,h=ci[k]
    lines.append(f'|{k}|{b:.5f}|{a:.5f}|{r:+.2f}|[{l:.2f}, {h:.2f}]|')
lines+=['','## 8 秒覆盖','','仅纳入 37848 个完整目标。按[既有运动形态定义](MODE_COVERAGE.md)计数。几何要求同一条轨迹 ADE ≤ 2 m 且 FDE ≤ 4 m。联合命中要求同一条轨迹同时匹配类别和几何。','',
'|指标|A2|新模型|恢复|丢失|变化及 95% 区间，百分点|','|---|---|---|---|---|---|']
for i,k in enumerate(['behavior_pp','geometry_pp','both_pp']):
    x=t['(35, 3, 2)']
    r,l,h=ci[k]
    lines.append('|'+['行为','几何','联合'][i]+'|'+''.join(str(x[key][i])+'|' for key in ['base','new','gain','loss'])+f'{r:+.3f} [{l:.3f}, {h:.3f}]|')
lines+=['','333 个恢复行为中，164 个恢复模态也通过几何标准。主规则参与了选择器设计。按 25°、45° 两套替代规则重算，行为净增分别为 23、37 个，联合命中净增 179、167 个。几何形态不能识别全部驾驶意图。','',
'## 分类型检查','','|类型|ADE3 降低率|ADE5 降低率|ADE8 降低率|FDE8 降低率|','|---|---|---|---|---|']
for k in ['vehicle','pedestrian','cyclist']:
    lines.append('|'+k+'|'+''.join(f'{100*(1-t[k][m][1]/t[k][m][0]):+.2f}%|' for m in ['ADE3','ADE5','ADE8','FDE8']))
lines+=['','测试中车辆 40412 个，行人 387 个，骑行者 261 个。行人 8 秒 ADE 在验证集改善、测试集退化，骑行者两组均退化。事后在验证输出中按目标类型回退 A2，整体 ADE3/5/8 为 0.44115、0.93049、1.83276，行为命中 37548。未将回退结果混入原测试，也未在 Planner 中启用。','',
'## 576 条计划并行性能','','单 GH200，三个固定验证场景，记录计划加扰动。交错运行，预热 5 次后 40 次计时。表内为中位数 / P95 毫秒，含 GPU 上的计划特征、解码、六模态输出和新模型筛选，不含 NDPNet、传输和规划。','',
'|目标数|原始 A2|共享特征 A2|新模型 PyTorch|新模型 CUDA|','|---|---|---|---|---|']
for row in timing:
    lines.append(f'|{row["targets"]}|'+''.join(' / '.join(f'{u:.3f}' for u in row['ms'][k])+'|' for k in ['base','a2_fast','slow','fast']))
lines+=['','CUDA 特征复用每目标的静态输入，在同一个核中计算每个计划的时空差异，避免构造完整跨时刻距离矩阵。对照三个场景完整计算，最大轨迹坐标分量差低于 0.00005 m。完整测试使用原特征函数，对 CUDA 和 PyTorch 的七候选筛选逐元素核对。','',
'原 Planner 读取 Top-1，在线实验只执行联合解码器，额外模态只供六模态接口调用。首次短程启动时输出目录覆盖权重路径，已分离配置并成功重跑。三个场景各 12 步通过压缩检查，首帧模态一致。未做全量闭环验证，未改正式配置。','',
'## 复现','','沿用 [README](README.md) 环境和既有缓存，在本目录执行。编译脚本面向当前 GH200，训练会写入 joint_v1。','',
'```bash','python joint.py joint motion diversity','bash build_joint.sh','python joint_eval.py','python joint_bench.py','python joint_test.py','python joint_stats.py','python joint_classes.py','python joint_report.py','AUDIT=1 A2_VERIFY_COMPACT=1 PREFIX_STEPS=12 bash online/joint.sh joint_compact_replay 948201ecfe2c560a-s2,d453b49dafae5dd5,d173d3a1c8fb5e8a 3','```','',
'[测试明细](../../../WOMD_interaction/gate_study/joint_v1/test.json) · [验证对照](../../../WOMD_interaction/gate_study/joint_v1/val.json) · [时延](../../../WOMD_interaction/gate_study/joint_v1/bench.json)']
Path(__file__).with_name('JOINT.md').write_text('\n'.join(lines)+'\n')
