# All-576 路由对照实验

[**A2_all and A6** — prediction heads, checkpoints, multi-plan inference and All-576 benchmark results](RELEASE.md)

从共享工作目录运行。依赖现有 ECP 环境、WOMD_interaction 冻结特征、run_30epochs、candidate_study、m2i_relation 及原始场景文件。关系编码沿用本地 ~/womd_interaction_work 和 ECP 的 M2I 实现。所有产物写入 WOMD_interaction/gate_study。重新计算时请为不同数据或权重另设输出目录，提取和关系计算会跳过已完成分块。

```bash
source ECP/setup/activate.sh
export RAD_OUTPUT="$PWD/WOMD_interaction" ERD6_DATA_ROOT="$PWD/WOMD_interaction"
export PYTHONPATH="$PWD/All576/src:$PWD/All576/runtime:$HOME/womd_interaction_work/schema:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=All576/research/gate_study
python "$study/extract.py"
python "$study/audit.py"
START=0 END=31 STRIDE=1 python "$study/relations.py"
python "$study/study.py"
python "$study/compare.py"
python "$study/multiplan.py"
```

可将 relations.py 按 STRIDE 拆分到多个进程，START 从 0 至 STRIDE 减一。每对独立执行 M2I 以匹配原验证缓存的 padding。训练阶段将特征一次性放到 GPU。所有模型输入都在 ERD-6 解码前可得。G4 屏蔽计划特征，G5 保留计划特征，G6 再加入按 ego 方向重排的 M2I 三分类概率。基础特征为原生模态概率、每秒轨迹点、相对位置、类型和冻结 agent 表示，计划特征为每秒位置差、跨时间最近距离与时差。

验证集内按场景 ID 固定五折。每轮三折训练、一折校准、一折评价，跨折拼接预测。训练归一化 Top-1 ADE 收益，Smooth L1，12 轮，AdamW，学习率 0.002，批量 1024。三时域收益权重 0.30/0.35/0.35。G3–G6 用校准折的 M2I 激活比例确定阈值，评价折激活量允许浮动。共同支持范围采用成功编码的 M2I 样本，其他回退原生。部署独立 G5 时仍需验证无 M2I 的支持范围判定。

结果为探索性估计。冻结预测器曾依据验证集选模。未使用正式测试集。背景目标仅取每个场景当前距离最近、未来完整、未被标为 reactor 的一个目标，不能据此估计无交互场景总体表现。late_proxy 指离线几何最近点两时间中较晚者超过 5 秒，不能解释为首次冲突。区间为固定折外输出、按场景重采样 2,000 次的配对 95% 区间，未包含重新训练的方差。多计划测试复用一个场景和扰动计划，计入特征构造与 Gate 打分，不含骨干网络、条件解码及规划。

## 独立训练实验

沿用上文环境和 31 个验证分块。以下命令从训练清单计算监督值，支持对已完成的特征分块续跑。路径与配置不变时可复用。按单卡资源选择一个或两个提取进程，双进程的显存峰值较高。若显存不足，使用默认单进程补齐未写完的分块。

```bash
set -e
python "$study/paths.py"
GATE_SPLIT=train python "$study/extract.py"
python "$study/independent.py"
python "$study/residual.py"
python "$study/replay.py"
python "$study/parallel.py"
python "$study/report.py"
```

双进程提取可将上述训练集 extract.py 一行替换为以下命令。

```bash
GATE_SPLIT=train GATE_RANK=0 GATE_WORKERS=2 python "$study/extract.py" &
first=$!
GATE_SPLIT=train GATE_RANK=1 GATE_WORKERS=2 python "$study/extract.py" &
second=$!
wait "$first"
wait "$second"
```

### 数据与训练方法

- 使用 train.jsonl 的全部 251,997 个场景条目。沿用原特征缓存，跳过原有不可用场景。每个有效场景纳入全部有未来标注的交通参与者中的 reactor，以及至多一名未来完整的最近背景目标。缓存按当前位置距离排序，训练和验证均核对场景与目标 ID。没有另行抽样纯无交互场景。
- 训练清单内按场景 ID 固定留出约 10% 校准路由阈值，默认激活比例为历史完整目标的 70%。另外报告 30%、50%、60%、80%、90% 曲线。冻结阈值后独立验证，实际激活数量允许浮动。独立 Gate 只要求目标历史完整，不调用 M2I。另存共同 M2I 支持范围下的路由结果。
- G4/G5 分别用历史和带计划的输入拟合三时域归一化预测收益。relation 以同一计划输入学习几何关系代理的二分类，负样本是未标注为 reactor 的近邻。训练均用 AdamW、12 轮、批量 2048、种子 3407。原 ERD-6 在同一训练清单上训练过，收益标签使用其训练内预测，仍需评估相对交叉拟合标签的偏差。独立验证只能衡量本次模型对未用于本次梯度训练的场景的表现，验证集已参与原选模及前期探索。
- A1、A2 使用当前 NDPNet 原生六模态、冻结 agent 特征与自车计划。A1 用两两误差差异加权的排序损失修正原始对数概率。A2 保持排序头冻结，在原生轨迹上每秒预测一个位置残差，初始位移固定为零，线性插值到 80 帧。用原生最优模态监督并惩罚过大的残差。损失按 0–3、3–5、5–8 秒独立区间赋权 0.30、0.35、0.35，额外加入 0.10 倍 8 秒有效端点误差。两头各自训练 12 轮，批量 4096。A1/A2 沿用 ERD-6 收益 Gate 作受控对照，尚未为新预测器重新学习专用路由。
- parallel.py 的原型一次输入多条计划，按计划和目标独立打分。两个小型头采用密集并行计算，按 Gate 选用结果，尚未使用稀疏跳过。复核空目标、重复计划、输入顺序、六模态概率和缓存结果。A1/A2 使用相同架构与打分，但 A1 直接复用原始轨迹。计时在 GPU 同步后统计，属于预测模块原型测量，不能替代闭环评估。
- 完整实验数据在 WOMD_interaction/gate_study/independent_247 与 residual_247 中。带后缀 _4 的输出仅用于小规模流程自检。最终摘要由 report.py 生成。
