# A2_all 与 A6 条件行为预测

两种模型均接收冻结的 NDPNet 六模态预测、目标上下文和候选自车计划。每个计划产生 8 秒、10 Hz 的目标局部轨迹。研究代码与历史评估单独发布，主仓库的默认规划器保持原配置。

|内容|A2_all|A6|
|---|---|---|
|模型|两个 ModeHead 分别排序、预测八个残差控制点|Joint 联合排序与残差，Motion 生成七类绝对候选，按规则替换一个低概率重复模态|
|权重|[rank.pt](../../checkpoints/gate_study/residual_247/rank.pt) 和 [offset.pt](../../checkpoints/gate_study/residual_247/offset.pt)|[candidate.pt](../../checkpoints/gate_study/a6_v1/candidate.pt)，含 joint、motion、mat，选型 combined8|
|训练|[residual.py](residual.py) · [独立训练](INDEPENDENT.md)|[joint.py](joint.py) · [A5](SIX.md) · [a6_fit.py](a6_fit.py) · [A6](A6.md)|
|离线评估|[精度](HELDOUT.md) · [模态覆盖](MODE_COVERAGE.md)|[完整指标](../../results/gate_study/a6_v1/test/results.json) · [风险](../../results/gate_study/a6_v1/risk.json)|
|闭环实现|[适配器](online/optimized_forecast.py) · [配置](online/a2.json)|[适配器生成](online/a6_stage.py) · [CUDA](joint_fast.py)|

## 直接运行

在仓库根目录运行。参考实现只需要 PyTorch、NumPy、pandas 及仓库源码。已在 Python 3.11、PyTorch 2.6 环境测试。下列合成输入检查无需数据集或 CUDA。

```bash
(cd checkpoints/gate_study && sha256sum -c SHA256SUMS)
python research/gate_study/predict.py
```

```python
import torch
from research.gate_study.predict import Forecast

net = Forecast("A6").eval()  # 或 "A2_all"
a = 3
x = dict(native=torch.zeros(a, 6, 80, 2),
         native_prob=torch.full((a, 6), 1/6),
         agent_features=torch.zeros(a, 128),
         types=torch.tensor([1, 2, 3]),
         origin=torch.zeros(a, 2), yaw=torch.zeros(a),
         ego_current=torch.zeros(2))
plans = torch.zeros(4, 80, 2)
paths, probs = net(x, plans, chunk=2)
top, indices = net(x, plans, chunk=2, top_only=True)
```

- 用真实的有效目标替换示例张量。native 表示目标当前朝向坐标系下的未来位移，native_prob 是六个概率。agent_features 是冻结主干的 128 维特征。types 对应车、行人、骑行者。origin、ego_current 和 plans 使用同一场景坐标系，位置以米计，yaw 以弧度计。计划从 0.1 秒开始。浮点输入使用 float32，所有张量和模型放在同一设备。
- P 个计划和 A 个目标返回 [P,A,6,80,2] 位置及 [P,A,6] 概率。top_only 返回 [P,A,80,2] 和 [P,A] 槽位编号。A6 新提案继承被替换槽位的概率，首选受保护。Top-1 路径跳过 Motion。该入口不含 NDPNet 特征提取、关系检测或规划打分。
- [verify_release.py](verify_release.py) 使用本地缓存和 CUDA 研究解码器作对照。三个场景各测试八个计划，目标数为 9、33、60。A2_all 坐标和概率一致，A6 最大坐标绝对差 1.53e-5 米。接近并列的 logits 在不同分块下可能改变首选，见[分批检查](A61_AND_PLANNER.md)。

## 实验边界与结果

[WOMD_interaction](DATASET.md) 历史测试清单含 31,500 个场景，统计 41,060 个交互目标。使用记录的 Ego 未来。历史测试曾用于模型诊断，预训练主干与自定义划分的重叠尚不能排除。All-576 原版对照使用 M2I 与本地 ERD-6，和仓库其他 VE-Hybrid 发布结果的候选集、权重有差异。

|指标|对应基线|A2_all|A6|
|---|---:|---:|---:|
|8 秒 Top-1 ADE，米，NDPNet 对照|2.11763|1.86362|1.80055|
|8 秒 minADE，米，NDPNet 对照|0.86109|0.81821|0.78978|
|InterPlan80，All-576 对照|72.428|75.395|70.232|
|Test14-Hard Reactive 272，All-576 对照|82.646|81.170|80.528|
|Test14-Hard 关系及条件预测，毫秒|487.91|57.65|55.17|

闭环固定种子 3407，使用 Top-1 和 4 秒评分，TTC 额外前视 0.9 秒。并发和运行负载不同，计时为实测描述。两个快速版本都未超过 Test14-Hard 原版。离线误差降低不能证明闭环安全性。A6.1 与第二候选提示仅为实验。

- [两套基准最终配对结果](../../results/gate_study/planner_comparison_v1/summary.json) · [Test14-Hard 完整报告](online/TEST14_FINAL.md) · [逐场景](../../results/gate_study/planner_comparison_v1/test14_final/scenarios.csv) · [InterPlan80](online/INTERPLAN80.md)
- [M2I 与 G5 路由的 28 次诊断仿真及第二模态排序检查](online/ROUTING_DIAGNOSTICS.md)
- [训练与门控实验](README.md) · [道路和运动学审计](FEASIBILITY.md) · [A6.1](A61_AND_PLANNER.md) · [第二候选离线分析与中期快照](online/PLANNER_COMPARISON.md)

## 复现实验环境

历史命令使用 Vista 的目录结构。原始 WOMD、nuPlan、地图、冻结主干、外部关系模型、样本缓存、仿真日志与编译产物需在本地准备。A2_all 和 A6 学习头已包含，独立推理无需加载辅助实验权重。训练从 [WOMD 缓存构建](womd_cache/README.md)、[候选特征代码](candidate_study/) 和 [训练说明](README.md) 开始。下列示例从仓库根目录运行，使用新实验目录以免覆盖已有结果。

```bash
export RAD_OUTPUT="$PWD/../WOMD_interaction"
export ERD6_DATA_ROOT="$RAD_OUTPUT"
export PYTHONPATH="$PWD/src:$PWD/runtime:$PWD/research/gate_study/candidate_study:${PYTHONPATH:-}"
mkdir -p "$RAD_OUTPUT/gate_study" "$RAD_OUTPUT/candidate_study"
cp -rn checkpoints/gate_study/. "$RAD_OUTPUT/gate_study/"
cp -n research/gate_study/candidate_study/*.py "$RAD_OUTPUT/candidate_study/"
bash research/gate_study/build_joint.sh
python research/gate_study/verify_release.py
```

CUDA 构建脚本面向 GH200 的 sm_90。更换架构需重新编译和验证。参见 [All-576 构建](../ve_hybrid_all576/README.md)。闭环使用独立的 All576 工作副本，先在根目录执行 `git apply --check research/gate_study/all576.patch` 与 `git apply research/gate_study/all576.patch`，再构建。补丁以主仓库 0079dfd 为基准。历史脚本依赖同级 ECP 环境、A576work、WOMD_interaction、nuplan，以及原始运行时依赖。主干和数据准备见仓库根目录说明。原版协议校验和历史回放还需要本地基线存档。

```bash
# 在新建的独立实验工作区中运行
bash research/gate_study/online/a6_full.sh 12
bash research/gate_study/online/a2_test14.sh
```

A2_all 的 InterPlan80 使用 [compact.sh](online/compact.sh)，第二个参数为清单 token 的逗号分隔字符串。汇总入口 [compare_planners.py](online/compare_planners.py) 和 [report_test14.py](online/report_test14.py) 读取完整的本地逐步仿真存档。已发布的结果表可直接用于比较。历史文档的本地目录和历史提交编号保留作溯源。
