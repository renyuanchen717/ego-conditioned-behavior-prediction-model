# A2_all 与 All-576 闭环诊断

本目录只用于隔离实验。运行入口把本目录放到 Python 模块搜索路径前端，在当前进程内用本地 optimized_forecast.py 实现 BatchedForecast 接口。只支持 a2.json。原研究目录的正式预测器和配置保持不变，启动脚本不会写入 primary。A2 的两个头来自 WOMD_interaction/gate_study/residual_247，特征函数来自 WOMD_interaction/candidate_study/rank_features.py。每个场景的 relations.json 记录实际权重哈希。历史日志字段 reactors 指接受修正的全部目标，不能解读为关系分类结果。

自车计划使用原有控制器跟踪后 0.1 至 8 秒的车身中心坐标。按 target_ids 重排邻车状态，在每个目标局部坐标系计算六模态排序和八个位置修正控制点。保留原有候选复用及尾批规则。先选择 Top-1 再插值该模态，GPU 每批最多 128 个唯一输入。没有执行 M2I 或 ERD-6，仍执行冻结的 NDPNet。原安全复核、4 秒主评分和额外 0.9 秒 TTC 不变。没有把远期诊断接入控制器。

## 复现

从共享 projects 目录在分配的 GPU 节点运行。需已安装原环境、数据、编译内核和上述权重。运行标识与权重、代码一一对应，换版本时请使用新名称，避免原调度器复用已完成记录。以下为本轮命令，执行中不要复用相同名称。

```bash
online=All576/research/gate_study/online
panel=168c4e592f1b5984-s2,948201ecfe2c560a-s2,cd0e827efbe85a8f-s2,71f182558ee95100-s6,d453b49dafae5dd5,d13124fa683654b4,d8a23f0cb78e5938,d3be3fa904135dd9,c88e29a426805b27,d173d3a1c8fb5e8a
AUDIT=1 PREFIX_STEPS=1 bash "$online/run.sh" a2_replay_v1 948201ecfe2c560a-s2,d453b49dafae5dd5 2
bash "$online/run.sh" a2_closed_v1 "$panel" 5
AUDIT=1 PREFIX_STEPS=12 bash "$online/compact.sh" a2_compact_check 948201ecfe2c560a-s2,d453b49dafae5dd5,d173d3a1c8fb5e8a 1
A2_VERIFY_COMPACT=1 PREFIX_STEPS=12 bash "$online/compact.sh" a2_compact_exact 948201ecfe2c560a-s2,d453b49dafae5dd5,d173d3a1c8fb5e8a 3
source ECP/setup/activate.sh
python "$online/check.py" a2_replay_v1
python "$online/paired.py" a2_closed_v1
python "$online/compact_check.py"
```

审计比较同次运行中完整解码所有候选与先复用再解码选中模态的结果，要求模态相同，最大位置误差小于 0.0002 米。首帧对照归档 panel，检查原始参考、跟踪结果、目标 ID、当前位姿与 CV 分数。条件分数允许随预测器变化。All-576 原审计独立比较完整候选和压缩评分的碰撞、TTC、进度及最终评分。

compact.sh 在独立输出目录复制少量脚本并应用 compact.patch。它只对唯一行做坐标转换、航向恢复和占用评分，归一化之前仍恢复全候选指标，导出审计数据时才还原完整预测。压缩与普通两次运行来自不同进程，独立记录跨进程位置和预测分散度差异。比较前 12 步决策，计时排除每个场景前 3 步，包含审计开销的首帧不进入计时。运行存在并发干扰，不能作为独占 GPU 的性能承诺。

## 远期接近诊断

沿用上级 README 的训练环境运行 python All576/research/gate_study/proximity.py。使用已记录的自车未来和 8 秒完整可见的 38,352 个验证集交互目标。事件定义为 5.1–8.0 秒内任一同帧中心距离不超过 5 米，并排除前 5 秒内已经进入该范围的目标。实际正例 846 个，负例 36,061 个。它只衡量相对位置接近，未引入车辆尺寸、碰撞责任或反事实响应。

|方法|漏报|误报|漏报率|
|---|---|---|---|
|M2I + ERD-6，Top-1 固定 5 米|500|208|59.10%|
|A2_all，Top-1 固定 5 米|460|297|54.37%|
|A2_all，Top-1 匹配误报数|523|208|61.82%|
|M2I + ERD-6，六模态匹配误报数|497|208|58.75%|
|A2_all，六模态匹配误报数|493|208|58.27%|

固定 5 米时漏报率差值的场景配对 95% 区间约为 −7.19 至 −2.25 个百分点，但误报增加。匹配误报数时，Top-1 按最小预测中心距离排序，六模态按进入 5 米范围的模态权重之和排序。使用验证标签匹配 208 次误报仅用于比较排序，不产生部署阈值。四例的六模态差距不足以确认安全改善。建议后续独立校准远期风险，再单独评估近场规则不变时的进度、停滞和 TTC。

[接近诊断明细](../../../results/gate_study/residual_247/proximity.json) · [回放核对](../../../results/gate_study/a2_replay_v1/check.json)

## 压缩路径验证结果

三组场景各 12 步，同一输入下共 21,432 条候选。先还原再转换与先转换再还原的世界坐标、航向和模态索引逐元素相等。三次首帧审计均通过原有全量评分对照。独立进程重跑的记录如下。

|首帧目标数|普通条件推理 ms|压缩条件推理 ms|普通规划 ms|压缩规划 ms|选择编号变化步数|
|---|---|---|---|---|---|
|1|12.56|11.46|694.26|703.77|0/12|
|18|87.28|21.82|677.56|624.49|3/12|
|105|516.44|53.30|1144.84|610.82|0/12|

跨进程不满足完全一致。18 目标场景第 2、7、10 步的选择编号和 CV 选择同时变化，第 2、11 步的复用行数有变化。105 目标场景首帧原始参考的第 4、6 列与历史面板存在最大约 4.74e−6 的差异，跟踪、ID 和 CV 分数相同。两个有普通版 A2 首帧文件的场景中，预测位置分量差最大约 1.53e−5 米，首帧分数完全一致。以上不能证明跨进程闭环决策完全相同。

[压缩复核明细](../../../results/gate_study/a2_compact_check/versus_expanded.json) · [闭环结果](CLOSED_LOOP.md)

## InterPlan 80 与远期风险实验

[完整配对结果](INTERPLAN80.md) · [独立验证集预测精度](../INDEPENDENT.md) · [温度校准明细](../../../results/gate_study/residual_247/late_calibration.json)

P0 为历史 primary，P1 为 A2 全目标压缩版。P2 和 P3 仅在六个指定场景分别给 P0 和 P1 加上远期风险项。它们复用各自原有的近场 Top-1 预测，额外取六模态，在每个目标局部坐标系检查 5.1–8.0 秒有向包围盒重叠。朝向由位移推导，低速时保留上次朝向。每个模态至少连续两帧重叠才计入，取第一次连续重叠的起始时间权重，权重从 1 线性递减至 0.5。各目标内按模态概率加权，对目标取最大值。原有评分乘以 1 − 0.05 × 风险值，保留原先的零分和后续安全复核。只有 risk.sh 启用该项。

温度用 WOMD 验证集完整可见的交互目标拟合，按场景 ID 奇偶分开。18,907 个目标用于按 Brier 分数选温度，19,445 个目标用于检查。这里的事件为远期任一帧中心距离不超过 5 米，保留前 5 秒已接近的目标，和上节漏报统计的分母不同。选出的 P2、P3 温度分别为 0.75、1.0。校准针对记录的自车轨迹及距离事件，不能据此把闭环包围盒风险解释为真实碰撞概率。

以下命令从 projects 运行。保持原有 primary 和权重，运行目录须与脚本对应。复用旧目录会跳过已完成场景。复跑单独保存，不计入主结果。

```bash
source ECP/setup/activate.sh
export RAD_OUTPUT="$PWD/WOMD_interaction" ERD6_DATA_ROOT="$PWD/WOMD_interaction"
export PYTHONPATH="$PWD/All576/src:$PWD/All576/runtime:$HOME/womd_interaction_work/schema:$PYTHONPATH" OMP_NUM_THREADS=1
online=All576/research/gate_study/online
python "$online/../calibrate_late.py"
PYTHONPATH="$PWD/All576/runtime:$PYTHONPATH" python "$online/test_late.py"
tokens=$(python -c 'import json; print(",".join(x["token"] for x in json.load(open("All576/results/ve_hybrid/interplan80/scenario_manifest.json"))))')
six=168c4e592f1b5984-s0,2d62c3139aa95007-s0,5016a2a4ad1350d6-s1,7bc92573f75d5a4c-dhgrom,d480a5d2b0fe5fe6-dhgloc,feb82815b92a5512-dhgroa
two=2d62c3139aa95007-s10,2d62c3139aa95007-s12
bash "$online/compact.sh" a2_compact_inter80_v1 "$tokens" 10
bash "$online/risk.sh" risk_P2_six_v1 "$six" 2 P2 0.05
bash "$online/risk.sh" risk_P3_six_v1 "$six" 2 P3 0.05
bash "$online/compact.sh" a2_compact_repeat_two "$two" 1
(cd All576/research/ve_hybrid_all576 && source env.sh && RUN=repeat_erd_two_v2 TOKENS="$two" WORKERS=1 AUDIT=0 python launch.py)
three=71f182558ee95100-s9,71f182558ee95100-s0,2d62c3139aa95007-s9
bash "$online/compact.sh" a2_compact_repeat_three "$three" 1
(cd All576/research/ve_hybrid_all576 && source env.sh && RUN=repeat_erd_three TOKENS="$three" WORKERS=2 AUDIT=0 python launch.py)
python "$online/inter80.py"
```

本轮在一张 GH200 并发运行，以上顺序执行可复核分数，耗时受并发影响。测试零权重时，两种预测器在 5016a2a4ad1350d6-s1 的前三步均未改变候选选择。零权重测试仅覆盖短前缀。
