# NAURA-RL-TopOpt 技术报告（自动生成）

> 生成时间：2026-11-20T15:18:39
> 数据来源标记：DEMO / NOT OFFICIAL；赛题评分：OFFICIAL_SCORING_UNVERIFIED
> 本报告只陈述已验证数据；未运行的项目明确标记未完成，不填充虚构结果。

## 项目背景

2026 第十届全国大学生集成电路创新创业大赛北方华创命题：基于强化学习的半导体设备温控部件拓扑优化设计。当前为可运行的 Python-only DEMO，未载入官方几何/材料/评分细则。

## 赛题需求追踪

详见 docs/requirements_traceability.md；评分状态 OFFICIAL_SCORING_UNVERIFIED。

## 物理模型

二维稳态热传导 div(k∇T)+Q=0，节点中心有限体积离散，界面导热谐平均保证通量守恒。应力/位移由快速求解器标记为未计算，仅 COMSOL 高保真链路可给出（本机 COMSOL 未安装，BLOCKED）。

## 几何与材料说明

DEMO 矩形截面 0.12×0.08 m，结构化 41×29 网格，含固定实体、设计域、热源、评价面与夹持区；材料参数见 configs/demo_2d.yaml（均为工程假设/DEMO，非官方）。

## 数值离散与边界条件

底部 Dirichlet 300 K，顶部对流 h=250 W/(m²K)，源区体热源，稳态直接求解 scipy.sparse.spsolve。

## SIMP-MMA 方法

SIMP 惩罚 + 圆锥核密度滤波 + Heaviside 投影 + 真正 MMA（CCSA 对偶），伴随梯度经有限差分校验。 优化摘要：{"best_objective": 8.551526962682036, "best_feasible_objective": 8.551526962682036, "n_iterations": 6, "feasible": true, "provenance": "DEMO / NOT OFFICIAL"}

## 强化学习状态与动作设计

24 维高斯 RBF 低维参数化，动作=参数增量；状态含设计向量、目标、温度指标、体积分数、剩余步数、热负载、约束违反，全部归一化，无测试集泄漏。

## SAC 训练方法

Stable-Baselines3 SAC，自动 CUDA/CPU 检测，checkpoint/恢复/TensorBoard/CSV 日志齐备。正式训练必须由用户在 PowerShell 手动启动；Codex 未进行任何正式训练。

## 奖励函数与约束

reward = 归一化改善 − 约束惩罚 − 评估成本，含终止奖励；重复访问不给改善奖励；高奖励不能覆盖硬约束，可行性由 SimulationResult.feasible 独立判定。

## 代理模型设计

PyTorch MLP 集成（3 成员）以成员间标准差作为不确定性；按设计族分组划分防泄漏。 代理模型尚未训练。

## 混合优化流程

RL 候选 → 快速 PDE 筛选 Top-K → 真实 MMA 局部优化 → COMSOL 验证（本机 BLOCKED）→ 约束过滤 → 排行榜与可追溯记录。

## 验证方法

共 11 项，PASS 11，FAIL 0。

## 性能对照

后端精度：FAST-DEMO，4 次运行。不同精度结果禁止直接排名；应力列为空（快速求解器不计算）。

## 计算成本分析

以实际记录的 fem_calls 与 wall_time_s 为准；COMSOL 调用数在无 COMSOL 环境下为 0。

## 典型结构展示

figures/ 下图像均由真实计算结果生成；缺失数据源生成“DATA UNAVAILABLE”占位图，绝不手工构造收益曲线。

## 失败案例分析

COMSOL 未安装 → 高保真链路 BLOCKED；STEP 导出缺少 CAD 内核 → BLOCKED_CAD_EXPORT；官方输入缺失 → DEMO 模式。

## 当前限制

热应力未验证；官方评分细则未核实；未进行正式 RL/代理训练；未生成 COMSOL MPH/STEP。

## 可复现运行命令

见 README.md「PowerShell 命令」章节，所有命令可复制运行。
