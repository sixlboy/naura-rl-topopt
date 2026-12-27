# PROJECT_STATUS — NAURA-RL-TopOpt

## 2026-12-03 v11 结构复审

`v9_sac_s2` 暂停工程定型。0.1 mm、100 V 冷启动记录峰值 3289.87 K，超过 3273.15 K 上限。末温回落，峰值时间步收敛待验证。当前掩码占满 8 × 8 mm 的方形栅格，约 24.75% 材料体素中心在直径 8 mm 圆柱外。见 [工程报告](reports/v11_final_report.md)与[结构复审](reports/v11_structure_review.md)。

## 2026-11-30 v7 后续（几何 / 高精度 / 泛化）

| 任务 | 结论 | 证据 |
|---|---|---|
| 官方几何约束 | 题目未许可 D8 外扩；v6 最佳 74.2% 体素在 D5 圆柱外、电极在盒角 | `reports/v7_geometry_compliance.md` |
| 高精度复核 14.37% | 补电极导热/温度相关瞬态/辐射收敛后增益 14.23–14.43%，全为正、瞬态 <3000°C | `reports/v7_high_fidelity.md` |
| 冻结策略泛化 | 18 run/0 梯度更新；s1 起点 6 种子 3 次可信增益，branch 起点 0 → 部分泛化 | `reports/v7_generalization.md` |

统一报告 `reports/latest_report.md` §10–§12 已含以上三章；交付物仍在 `runs/current/`。

## 2026-11-30 v6 面向 0–3 μm 有效辐射的三维 RL — 最终结果

| 项 | 状态 | 关键实测数字 |
|---|---|---|
| 已知改善结构机理 | **DONE** | `branch_stubs` +8.45%（204.18→221.43 W）中 **63.7% 来自输入功率**（R 35.587→33.795 Ω，P_in +5.30%），**36.3% 来自效率**；效率项面积 −17.26 W、T⁴ 加权表面 +33.55 W、自遮挡 +0.95 W。新增短支只贡献 0.29 W（1.7%，平均 1072 K、0.01% 焦耳热）——**冷支路不是增益来源**，真正收益是主流道削薄后整体升温。`reports/v6_radiation_mechanism.{json,md}`。 |
| 辐射敏感动作 | **DONE** | 发现 1 设计胞薄鳍在 k=2 多数粗化下不可分辨（实测 R/band1 与父完全相同）；改为整个 2×2×2 求解格块等量迁移。探针接受率 66.7%，**接受动作 100% 改变求解格**，中位移动 384 胞 / 5.74 mm²；9 项单测通过。`reports/v6_block_action_probe.json`。 |
| 真实辐射响应数据集 | **DONE** | 43 个真实 100 V 样本，族级 train/val/test = 18/8/17；标签 GAIN 1 / LOSS 14 / AMBIGUOUS 20 / SUBGRID_INVISIBLE 8；噪声下限 0.024%（同结构换视角因子种子）。方向模型 train/val/test 符号准确率 1.00/1.00/0.83。`data/radiation_dataset/v6_dataset.json`。 |
| SAC 目标修正 | **DONE** | band1 相对起点有界反馈（tanh 3%）+ 温度裕量硬门（<150 K 不发奖并 −0.30）+ 方向模型有界 shaping（噪声内返回 `NO_SIGNAL`）+ 寿命掩码。修正反馈时机：真实复评必须在 reward 构造前完成；旧时机版本保留为 `sac_radiation_no_fb` 臂（其 reward 曲线与 v5 目标消融逐位相同，证明 band1 从未进入学习）。 |
| 多种子公平对照 | **DONE** | 同 S1 起点 / 400 步 / 0.2 mm / 每 run 5 次真实 100 V 复评 / 3 seeds。v6 辐射反馈最佳 band1 **+14.37%**，均值 +12.53%，新可行结构 12 个；局部随机 +2.11%；v5 原始与拓扑 SAC 新可行 0、band1 无提升；同动作 +v5 目标消融亦 +14.37%（说明增益主要来自动作空间）。`reports/v6_fair_comparison.{json,md}`。 |
| 最佳结构独立复核 | **DONE** | `v6_sac_rad_fb_s1` step 100，hash `sha256:16111883f443db4ff273b77337256562`；从 `best_shape.npy` 重解 204.18→**233.53 W（+14.37%）**，R 32.321 Ω、P_in 309.39 W、T_max 1775.3 K（裕量 1498 K）、1 连通块、等体积且电极未变。分解：输入功率 21.03 W（71.7%）/ 效率 8.32 W（28.3%）；新增表面仅 2.15 W，共有表面升温 +28.32 W。`reports/v6_best_structure.{json,md}`。 |
| 工程清理与输出 | **DONE** | dry-run 后删除 5676 文件 / 5.40 GB，`runs/` 6.6→2.3 GB；22 个被引用文件跳过，128 个失败项均为已随父目录删除的 `.pytest_*` 帧。`runs/current/` 只发布 7 个交付文件 + `manifest.json`（含两种几何 hash 便于溯源）。`output_level: minimal/standard/debug` 三档落地，minimal 烟测通过。 |
| 核心问题 | **是** | SAC 首次在真实 100 V 约束下找到相对起点可信有效辐射提升的新三维结构：+14.37% ≫ 0.024% 噪声下限，依据为重新求解的净 0–3 μm 功率而非 reward/hash/电阻。`branch_stubs`（+8.45%）是先验扰动、未作起点，先验成本为零。统一报告 `reports/latest_report.md`。 |

> 限定：该结构仍在未核准的 8×8 mm 盒包络内，官方 D5 圆柱下不合法；端点接触与电极导热未建模；band1 为双带近似，正式 reward 保持 `None`。增益中 71.7% 来自固定 100 V 下电阻下降所增加的输入功率，属于真实电热耦合，不是调高电压或放宽温度上限的虚假奖励。

## 2026-11-27 v5 可行结构保持的三维 RL（拓扑保护动作）— 最终结果

| 项 | 状态 | 关键实测数字 |
|---|---|---|
| 体积投影诊断 | **DONE** | g0 247752 → g1 296400；新增 48648（46208 在 x/y 折返间隙）；无单胞级桥接，但电极 A 最大跳数 31141→18995（**−39.00%**）= 累计并联短路；100 V 等温 R 8.724→5.151 Ω（−40.95%）、I +69.35%、q_Joule 峰值 +186.81%；D8 外 55928→74556 格（其中新增 18628）；12 个真实 local 动作中 4 个的修复新增格落入已识别间隙。`reports/v5_projection_diagnosis.{json,md}`。 |
| 拓扑保护动作与缺陷修复 | **DONE** | 等体积一对一交换、禁填已识别间隙、>8 跳桥接拒绝、体积不符拒绝（不修复）、电极/单连通/最小间隙动作内验证、拒绝原因逐动作留痕；`allow_topology_change` 全局拓扑变化须通过长路径+无桥接验证。修复可行起点 `envelope` 错误（D5→未验证 D8 盒）；首轮包围盒 6 面加料耗尽导致 207/207/214 步停止、累计 360 次 `NO_CANDIDATE`，已改为导体邻近非间隙表面加料 + 冗余表面移除 + 6 邻域间距。`v5_objective` 使冷态 R 不再是可行结构主要 reward，寿命保持掩码。 |
| 真实 100 V 新旧动作对照 | **DONE** | 修复前后各 3 个显著等体积扰动全部 `feasible=True`，hash/R/T/band1 均变化；band1 相对 S1 最大变化 <0.05%，**无可信辐射改善**。烟测 6 步：原始动作 1/3 可行，拓扑保护 3/3 可行且 step>0 新 hash。`reports/v5_topology_probe{,_fixed}.json`。 |
| 四臂公平对照 | **DONE（全部完成）** | 同一 S1 起点、同一 0.2 mm 求解格、同一完整 100 V 复评预算（每 run 5 次）；局部/原始 SAC/拓扑 SAC 各 400 步，全局搜索 5 步每步复评。step>0 新可行结构：局部随机 **15**、全局搜索 **4**、原始 SAC **2**、拓扑保护 SAC **3**（合计 24）；局部随机最佳 band1=208.44 W（相对 S1 **+2.06%**，阈值边缘，非 SAC 创新）；两个 SAC 臂 band1 无提升。拓扑臂拒绝 525 `DISCONNECTED` / 145 `SHORTCUT_BRIDGE` / 82 `MIN_GAP`；无提前停止。`reports/v5_fair_comparison.{json,md}`。 |
| 多起点精修 | **DONE** | S1 / `branch_stubs` 各 100 步；`branch_stubs` 后续结构 100 V 温度与 band1 合格但 `single_connectivity=False` / `coarse_guard_rankable=False`，不计可行——动作有效性与物理评价的具体原因，非步数不足。`branch_stubs` +8.45% 始终是结构化扰动。 |
| 日志与最终三维图 | **DONE** | 14 个运行目录全部含 `result.json`、`telemetry.jsonl`、`final_shape.png`；`final_shape.png` 均从真实 mask 用 Phase 9v 渲染器生成，35.264°/−45° 等轴测、标 A/B 与可行性状态。 |
| 全量测试 | **DONE** | 399 passed / 1 skipped（400 收集）；`tests/unit/test_v5_topology_actions.py` 6 项通过；`--basetemp=.pytest_v5_final` 避免临时目录批量清理守卫误报。 |

> 判定纪律：新动作证明的是**可行保持率**与**真实新拓扑生成**，不是辐射提升；局部随机 +2.06% 是阈值边缘的随机基线；`branch_stubs` 的 +8.45% 不是 RL 成果；官方包络/接触/电极导热仍未核准，正式 reward 保持 `None`。首轮早停/候选耗尽证据保留在 `runs/official_rl_train/v5_experiments/`，最终对照取自四个重跑目录。

## 2026-11-26 v4 物理可行候选驱动（S1 复核 / 可信辐射 / 可行起点 RL）

| 项 | 状态 | 关键实测数字 |
|---|---|---|
| S1 三维物理复核 | **DONE（11/11）** | hash `6da96cdebb6f3aa4910f`、296400 格、0.2 mm 粗化 phantom_edges=0；**发现 v3 外层 5 次/1.0 K 未收敛**（用尽 5 次、末次 dT=20.61 K），12 次/0.2 K 下 9 次收敛：T_max 1658.53→**1654.71 K**、R 35.203→**35.578 Ω**；电学 ΣQ 与 I·U 偏差 1.52e-10；T_max(实体)=T_max(全场)=1654.71 K 且热点不在电极；每端 5/5 设计格；**投影补 48648 格（46208 在折返间隙）使冷态 R −41%**，是几何副作用；74556 格（25.2%）在 D8 外；瞬态为固定焦耳源快照（源码确认不重解电学）；电极导热上界 6267–10455 W `NOT_MODELED`。`reports/s1_physics_review.{json,md}`。结论仍为 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`，**官方可行=否**。 |
| 0–3 μm 辐射可信度 | **DONE（有条件）** | 光谱误差 7.77e-16；稠密互易 1.39e-16 / 稀疏 ff=4 2.60e-8；凸体自视 0.0109、逃逸 0.9968；屏蔽板 F 0 vs 0.1199；S1 遮挡独立重算 17.21% vs 17.35%（0.15 pp）；n_rays 4 vs 8 差 0.96%。`usable_as_formal_objective=true`（**仅相对排序、差异 >2%**），硬条件 h≤0.2 mm、ff=4 标注近似、披露电极导热。C4b FAIL 是 0.5 mm 用法失败，禁作网格误差。`reports/band1_radiation_validation.{json,md}`。 |
| S1 响应面 | **DONE（9 候选，不限制蛇形）** | 真实 100 V 耦合：`s1_base` 35.578 Ω / 1654.71 K / 204.23 W；`branch_stubs` 33.785 Ω / 1735.95 K / **221.49 W（+8.45%）**——更好的不同拓扑确实存在，但由结构化物理扰动发现，非 RL。`wire_0p3_pitch_0p6` R=9.60 Ω 但 T=3977.5 K 超温；三个候选 R<1 Ω 且辐射>电输入，判为投影诱发并联短路并剔除；三个几何不连通不参与排名。`reports/s1_response_surface.{json,md}`。 |
| 可行库与证据合并 | **DONE** | 内容寻址 geometry_hash + 逐通道 trust + append-on-write；`scripts/merge_library_evidence.py` 将 `s1_series_box` 与 `s1_base`（同 hash `6da96cdebb6f3aa4910f`）按最强证据统一，未新增求解，`reports/library_evidence_merge.json` 留痕。 |
| v4 训练框架 | **DONE（不新增 RL 算法）** | 约束优先 `best_feasible` 按已验证 band1 排序、`formal_objective=None`；可行起点继承真实端点斑块电极（修复过 1561 K/34.6 Ω 与库不一致的 bug）；0.2 mm 动作/筛选/复评（`official_eval_coarsen=2`，0.5 mm 会假报 OPEN_CIRCUIT）；稀疏辐射回退 n_rays=4/far_field=4；**AGENTS 规则 115 落地：每次训练结束自动出 `final_shape.png`**，15/15 运行均已生成。 |
| v4 正式对照（5 臂 × 3 seeds × 600 步） | **DONE（负结果）** | 圆柱/随机/局部三臂 3/3 运行**全程零次温度合格**（0/7 复评）；带先验两臂仅 step 0 可行（1/7=0.143），随后 6 次复评全超温。15 次运行中 step>0 的可行解 **0 个**，带先验臂相对起点 band1 增益 **0.00 W**。随机臂无可行解 → band1 的 `arm_mean−arm_std>random_mean` 判据无定义，`ARM_FEASIBLE_RANDOM_NONE` 仅为存在性差异。混合臂 seed2 起点即 `branch_stubs`（221.43 W），非 RL 发现。`reports/v4_fair_comparison.{json,md}`、`reports/unified_v4_report.md`、结果 `runs/official_rl_train/v4_experiments/`。 |
| 台账与测试 | **DONE** | v3 台账更正为"v3 新训练 9 次（C1/C2/B2），分析共 21 份结果"（`reports/v3_experiment_ledger.{json,md}`）；v4 全量单测 **389 passed / 1 skipped**（390 收集）。 |

> **核心问题答复**：在真实 100 V 硬约束与 600 步预算下，RL **没有**进一步改善有效辐射，也**没有**发现新的可行拓扑；"存在更优的不同拓扑"（`branch_stubs` +8.45%）是真实物理响应面的结论，不是 RL 的结论。S1 先验的获取成本（9 候选、3 次真实 100 V 求解、102.6 s）必须计入，不能把 step 0 可行当作搜索效率。

> 判定纪律：`SCREEN_ONLY` 不升级；D8 外扩/端点接触假设不升级；300 W 诊断不冒充 100 V；超温迭代不写稳态；官方 reward 保持 `None`；`PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS` 不得写成官方可行。

## 2026-11-25 基于物理推导修正 SAC（Model A/B/C）

> 新任务书再次授权 agent 自主训练/多种子对照（AGENTS 规则 107 取代 106 的范围限制），
> 物理口径一律不变（100 V / 3273.15 K / 钨物性 / 等体积整数约束；正式 reward `None`）。

**算法修正（已落地并通过单元测试）**：公式—代码映射 + PDE 功率守恒审计；PBRS
（`r'=r+γΦ(s')−Φ(s)`，有界/版本冻结 `pbrs-v1-23e52d8dbc`，no-op 显式抑制，删除旧 3.774 Ω
密集电势）；100 V 瞬态四类风险状态；约束 SAC 独立 Critic + 双向 λ + 当前策略成本估计；
真实物理多任务由 `use_physics_aux` 真正门控。发现并修复 3 个真实缺陷：驱动未传递算法开关、
`use_physics_aux` 只上报不生效、PBRS 下旧电阻电势仍在奖励里。

- 全量单测：**377 passed / 1 skipped**；公式报告 `reports/formula_code_consistency.md`。
- 配置：`configs/train_corrected_experiments.yaml`（B/C 各 3 种子 × 2000 步，同预算/物理/课程）。
- 状态：`训练已于 2026-11-25 22:02:12 完成分析：sac_full n=3 R=0.00552539±0.00135025 Ω / sac_pbrs_v2 n=3 R=0.0057793±0.00117179 Ω / sac_physics_v2 n=3 R=0.0043569±0.00030279 Ω / sac_pbrs（v1 作废） n=3 R=0.00494824±0.0013263 Ω / sac_physics（v1 作废） n=3 R=0.00577251±0.00124215 Ω / random n=3 R=0.0048489±0.00074598 Ω / global_search n=1 R=0.00748354±0.0 Ω。五问判定：Q1=SUPPORTED; Q2=NOT_SUPPORTED; Q3=NOT_SUPPORTED; Q4=NO。结论以多种子分布为准，v2 为进入判定的修正模型，v1 因课程/标签缺陷作废，详见 reports/corrected_sac_delivery.md。`
- 报告：`reports/corrected_sac_delivery.md`（含五个必答问题的数据驱动判定）。

## 2026-11-26 v2 负结果归因 / 独立物理基准 / v3 消融（本轮最终状态）

| 项 | 状态 | 关键实测数字 |
|---|---|---|
| 独立三维物理基准 | **DONE** | S0/S1/S2 均 296400 整数格、单连通、每端 1 接触斑块；R∝L/A 标度 PASS；0.2 mm 拓扑保持、0.5 mm 失效。官方域 `UNVERIFIED`；外扩 S1 在 D8/端点假设下 100 V 稳态 R=35.203 Ω、P=284.063 W、T_max=1658.53 K、能量残差 5.79e-6 → `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`。固定源快照瞬态 T_max=1653.38 K、t_cap=null，非全耦合瞬态。报告 `reports/physics_feasibility_benchmark.{json,md}`、`reports/coupled_series_case.json`。 |
| 几何 bug 修复 | **DONE** | 修复中心线半宽 snap 导致上端电极为空；修复 `np.ogrid` 轴序写反导致端点斑块落到 `(cy,cx)`。新增 `tests/unit/test_feasibility_benchmark.py` 4 项，phase9b 两项回归恢复。 |
| v2 只读归因 | **DONE** | B 的 PBRS R 项 87–95% 步数为 0；C 的 λ_thermal 饱和到 50、热成本恒为 1；辅助头有真实标签但 encoder/actor 输入 detached，无共享编码器梯度冲突。`reports/v2_attribution_audit.{json,md}`。 |
| v3 模块消融 | **DONE（v3 新训练 9 次；分析共 21 份结果）** | **台账更正**：9 次新训练仅为 C1/C2/B2 各 3 seeds；A/B/C3 为既有 v1/v2 结果复用，v3 未重跑（逐文件核对见 `reports/v3_experiment_ledger.{json,md}`）。A/B/C1/C2/C3/B2 均 2000 步、同课程、同物理、seed{0,1,2}。B=0.005779 Ω；C1=C3=0.004357 Ω 且三项指标逐种子逐位相同 → 约束 Critic 单独复现退化、辅助头零效应；C2=B；B2=0.006411 Ω、合法率 0.7908、Phi_R=0 率 0.0008，但保守判据仍未超过随机。所有方法官方可行=0、100 V 全超温。新目录 `runs/official_rl_train/ablation_v3`，不覆盖 v2。 |
| 连续温度信号 | **DONE** | 轨迹/t_hit/升温率/空间场 `VERIFIED_NUMERICALLY`；能量账 `INCOMPLETE_RADIATION_ONLY`；仅作连续排序反馈，不作官方评分/安全证明。`reports/continuous_thermal_signal.{json,md}`。 |
| 统一报告 | **DONE** | `reports/unified_v3_report.md` + `reports/v3_ablation_analysis.{json,md}` 回答七问；`scripts/analyze_v3_ablation.py`、`scripts/build_unified_report.py` 纯读取真实产物生成。 |
| 全量测试 | **DONE** | 383 收集：**382 passed / 1 skipped**（独立 basetemp，避免 pytest 临时目录 bulk-delete guard）。 |

> 判定纪律：SCREEN_ONLY 不升级；D8 外扩/端点接触假设不升级；300 W 诊断不冒充 100 V；发散温度不写稳态；正式 reward 保持 `None`。

> 标记：`DONE` 已实现并通过低成本测试；`PARTIAL` 部分实现；`BLOCKED` 因环境/输入阻塞；`UNVERIFIED` 未核实。
> 所有自带数据为 `DEMO / NOT OFFICIAL`。最后更新：2026-11-24（**真实三维 SAC 训练已执行完成**，见下一节；此前"UNTRAINED"表述均为 2026-11-23 及更早的历史记录）。

## 2026-11-24 真实三维 SAC 训练（已授权执行）

> 授权变更：本轮撤销"正式训练只能由用户手动启动"的约束（`AGENTS.md` 规则 103），
> **不放宽任何物理口径**（100 V / 3000 °C / 材料物性 / 等体积整数约束均未修改）。
> 训练代码：`official_rl/train_runner.py`（自写 SAC，非 SB3）；驱动：`scripts/run_rl_experiments.py`。

| 项 | 实测值 |
|---|---|
| 主运行 | `sac_full_s0_6000`，6000 步，4 阶段课程（A/B/C/D 各 1500） |
| 环境 | `E:\Apps\Python312\python.exe`，torch 2.11.0+cu128，CUDA True，RTX 5070 Ti 16 GB |
| 梯度更新 | 5953 次，权重改变核验 `True`；Replay Buffer 6000 条真实转移 |
| 最佳 SCREEN_ONLY 电阻 | `0.007577 Ω`（初始 `4.06e-5`，约 187×），**非官方指标** |
| 合法动作率 | `0.8635`；去重几何候选 `5181`；接受改进 `344` 次 |
| 真实 100 V 耦合复评 | `61` 次（真实 PDE，100.8 s），**全部 `OVER_TEMPERATURE`**，官方可行结构 `0` |
| 300 W 诊断 | `150` 次（250.2 s），T_max 随几何真实变化（14 个不同值，`2372 K` 量级） |
| 墙钟 / Checkpoint | `4093 s` / `23` 个（250 步间隔，支持续训，审计计数一并恢复） |
| 演化动画 | `88` 帧真实历史（stride 20，零插值）→ `MP4` + `GIF` + 逐帧 CSV |

**交付物**：`reports/official_rl_training.md`（9 项交付）、`runs/official_rl_train/delivery/`
（`best_structure.stl`、`learning_curves.png`、`fields/*.png` 六张真实场图、`phase9v/history.mp4|gif`、
离线 `review.html`）。

**公平对照结论（8 个真实运行，详见 `runs/official_rl_train/experiments/comparison.json`）**：

- 同预算 2000 步：3 个 `sac_full` 种子 R = 0.004094 / 0.005706 / 0.006776 Ω，中位数 0.005706 Ω；
  `random` 0.005660 Ω（比值 1.01×，无显著差异）。此前"6000 步 SAC 优于 2000 步随机"的说法已撤回，
  因为课程按进度比例分配，两者不可直接比较。
- `global_search_s0_2000` 0.007484 Ω，但实测消耗 6616 次 PDE（其中 4616 次候选筛选 PDE，
  此前面板漏计，已修正并加入回归测试）；SAC 2000 步仅 2000 次 PDE。
- 同预算 6000 步：`sac_full_s0_6000` 0.007577 Ω vs `random_s0_6000` 0.006753 Ω，+12.2%；
  两者均 6000 次 PDE。这是本轮唯一支持学习策略优于随机的证据，但**单种子、单预算点**，
  且不改变"官方可行结构为 0"的结论。
- 所有方法的 100 V 真实复评全部 `OVER_TEMPERATURE`，官方可行数量均为 0。

**诚实边界**：正式 reward 与官方评分仍为 `None`（辐射/寿命 `UNVERIFIED`）；100 V 无稳态解时
温度一律 `null`；STL 签名体积与等体积格数一致，但非流形边来自仅棱接触（数量见交付报告），
STEP 因无 B-rep 内核仍标 `BLOCKED`。

**公平对照**：`sac_full`（完整多物理）、`sac_standard`（无热学阶段/辅助头）、`random`、
`global_search` 在**同一 12 维动作空间、同一 L1 物理评价器、同一课程比例、同一步数预算**下运行；
等预算表只收录计划长度等于预算的运行，长运行单列，结果见
`runs/official_rl_train/experiments/comparison.json`。


## ⚠️ 重要更正：官方赛题研究对象核查（2026-11-23，代码零改动）

> 证据区：`research/official_problem/`（原图、26 张原分辨率切图、逐字转录、形貌/评分/偏差分析、离线 HTML 报告）。
> 本节**推翻了第一至第八阶段所依据的题目假设**，但**不否定**那些工作作为数值方法/工程底座的价值。读下文任何"赛题"字样时，请以本节为准。

| 项目 | 校正后的官方事实 | 此前工程的假设 |
|---|---|---|
| 研究对象 | **实心纯钨圆柱坯料** D5 mm × H15 mm，两端电极 | 二维矩形温控板 120×80×5 mm |
| 热源 | 自身**欧姆热**（100 V 直流） | 外部体热源 1.5 W（三颗 die） |
| 主导散热 | **表面辐射**（0–3 µm，射向室温黑体，含自遮挡） | 固体导热 → 两端 Robin 冷板 |
| 温度量级 | 2000–3000 K | ΔT = 2–6 K（绝对 ~300 K） |
| 目标 | 净辐射功率最大 + 寿命最长 + 全生命周期平均辐射功率最大 | 工作表面温升最小 |
| 体积约束 | **等式**（严格相等） | 上限 0.15 |
| 失效机制 | 表面蒸发 → 特征尺度变化 ≥20 % | 无 |
| 离散分辨率 | **0.1 mm（官方钉死）** | 网格嵌套族 30/60/120/240 自选 |

**形貌判定**：图 2/3/4 中那条"螺旋"是**表面初始起伏**（一维正弦，幅度 200 µm、周期 500 µm）的失效机理示意图，**不是**初始形貌、**不是**目标形貌、**也不是**优化结果。像素测量幅度/周期 = 0.402，官方 200/500 = 0.400。

**三个未解决的前置问题**（第九阶段已把第 1 条量化到底，另两条仍待官方答复）：

1. `OPERATING_POINT_UNVERIFIED` —— 100 V 与 5×15 mm 实心钨棒不自洽。**第九阶段已精确量化**：等温 100 V 焦耳功率 `2.463e8 W`，3273 K 辐射容量 `509.2 W`，差 `2.85e4` 倍；平衡只需 `0.592 V`。结论是 `INFEASIBLE_BY_ORDERS_OF_MAGNITUDE`，**不是**求解器问题。仍需官方澄清"100 V 是否为器件端电压、是否有串联限流/母线条件"。
2. `SCORING_VERSION_UNVERIFIED` —— 官网 2026-07-02 调整过"性能达成度"，细节仅在钉钉群 `165455006855`。第九阶段报告因此**不引用任何分值得出结论**。
3. "迭代 ≤500 次"中"一次"的定义未明 → 直接决定 RL 的可行性判据；第九阶段在 `official3d/spec.py::UNVERIFIED['ITERATION_DEF']` 登记，未假设。

> 代码现状：`grep -ri "radiation|stefan|view factor|evaporat|joule" src/` 命中 **0**。工程底座（模块化、审计、CLI、137 测试、统一评价协议）可迁移；物理内核与目标需替换。

---

## 第九阶段核心结论（2026-11-23，正式赛题物理基座）

> 阶段目标原文：*"现在开始第九阶段物理基座开发，优先完成几何、电流、焦耳热及基础辐射计算。本轮不追求生成螺旋形貌，不允许为了获得指定形状而调整物理参数或奖励函数。"*
> 全部数值：`runs/phase9/*.json`；流水线 `scripts/phase9_commands.ps1 -All`；单命令 `python -m naura_topopt p9-all`（约 55 s）。
> 交付报告：`reports/phase9_delivery.md`（另有 5 份专题报告）；六个必答问题的数据依据见其 **§6**（每个结论都标注生成它的 JSON 字段名）。

| 项目（P0–P7） | 状态 | 关键实测数字 |
|---|---|---|
| **P0 冻结官方问题** | **DONE** | 8 项 `UNVERIFIED` 登记；`from_config()` 会对改动官方值的配置抛错 |
| **P1 三维自由拓扑几何** | **DONE** | 设计格 0.1 mm → `296400` 体素、`296.400 mm³`（解析 `294.5243`，+0.637%）；整数投影后桶形族全部 `exact=True`；连通块恒为 1、孤立格 0 |
| **P2 三维电流与欧姆热** | **DONE** | 离散解析电阻误差 ≤`5e-14`；电流守恒 `3.8e-16`；焦耳平衡 `1.6e-14`；三维解比一维串联解高 `3.65%`（a=0.5）/`8.25%`（a=0.8），且不随网格消失 |
| **P3 三维热传导与表面辐射** | **DONE** | 稳态能量不守恒 `5.5e-6`（300 W → `2913.9 K` / `2640.7 °C`）；灰体解析 `1.1e-7`；瞬态热容首步 `2.1e-9`；屏蔽层互视→`0`；P(0–3 µm) 网格 1.0/0.5/0.25 mm = `193.7/243.5/245.4 W` |
| **P4 蒸发与寿命审计** | **PARTIAL（按设计）** | `EVAP_SIGN_UNRESOLVED`：字面 B 比图 1 高 `1e29–1e44` 倍；`LIFETIME_DEFINITION_AMBIGUOUS`：区间 `650–1171 h`（跨度 1.8×）；**不宣布寿命** |
| **P5 三维可信度验收** | **DONE** | **44 项：PASS 35 / INFO 9 / FAIL 0 / BLOCKED 0 → gate PASS**；含 V5b–V5e 双路径互校与 100 V 耦合实测 |
| **P6 统一评价与 RL 准备** | **DONE** | 八项官方指标 + 成本；桶形族电阻/R₀ 的网格收敛与闭式对齐（一维 +5.5%→+1.7%，+15.9%→+3.2%） |
| **P7 交付** | **DONE** | STL `2720` 三角面；**STEP `BLOCKED`**（无 B-rep 内核，拒绝改名 STL）；13 张图 + 6 份报告，全部从 JSON 自动生成 |
| **SAC 训练** | **TRAINED（2026-11-24）** | 6000 步真实训练完成，见文首"真实三维 SAC 训练"节；本节其余数字为该轮之前的记录 |

**三条硬结论（必须与任何后续结论一起引用）**：

1. **100 V 在实心坯料上不存在低于 3273 K 的稳态解。** 等温 100 V 焦耳功率 `2.463e8 W`，3273 K 全表面辐射容量 `509.2 W`，比值 `2.85e4` → `INFEASIBLE_BY_ORDERS_OF_MAGNITUDE`；平衡需端电压 `0.592 V`；绝热到达 3273 K 的时间下界 `1.86e-4 s`。**官方 100 V 未被修改**，所有低温算例标 `DIAGNOSTIC_NOT_OFFICIAL`。
2. **提高电阻的唯一杠杆是路径长度。** 固定体积下 `R = ρL²/V`。达到 `19.64 Ω` 需路径 `2.534 m`、`168.9` 道折叠、等效方丝 `3.41` 个体素；所需平面间距 `47.4 µm` **小于 2 个设计体素（200 µm）** → `planar_packing_feasible = False`，**平面蛇形路线在 0.1 mm 下不成立**。理论 `R_max = 2653.7 Ω`、`P_min = 3.77 W`，故 `achievable = True` 仅是必要条件，不构成任何可实现结构。
3. **温度均匀性不是瓶颈，量级失配才是。** 钨 k≈110 W/(m·K) 使 300 W 下径向峰峰值仅 `14.3 K`（2900–2914 K），与 `q'''r²/(4k)` 量级一致。给定功率下改变形状对 P(0–3 µm) 的影响 < 1%。

**与 v4 的关系**：v4（`demo_2d_v4_three_die_dual_sink`）**降级为独立 DEMO**，配置/`runs/phase8/`/`reports/phase8_*.md` 均未覆盖；`official3d/` 与 v4 **代码互不 import**。第一至第八阶段的结论仍作为算法、接口与测试底座有效，但**不再描述本赛题的物理对象**。

**仍未解决、必须由官方澄清的项**（`official3d/spec.py::UNVERIFIED`）：100 V 是否为器件端电压及有无串联限流；外形允许扩展范围；蒸发公式 B 的符号；2026-07-02 评分修订原文；寿命 `L_i` 的完整判定方法；电极接触面积与接触热阻；"温度均匀性"定义式；"迭代一次"的定义。

---

## 第九阶段补充复审（2026-11-23，`phase9b`：可行性 / 有效辐射目标 / 体积 / RL 准入）

> 阶段目标原文：*"官方物理约束可行性、有效辐射目标与三维拓扑优化准入验证……现在执行专项验收，不开发新的强化学习算法。"*
> 全部数值：`runs/phase9b/*.json`；流水线 `scripts/phase9_commands.ps1 -B9`；单命令 `python -m naura_topopt p9b-all`（约 130 s，`--quick` 约 90 s）。
> 四份报告：`reports/phase9_feasibility_review.md`、`phase9_radiation_objective_audit.md`、`phase9_volume_consistency.md`、`phase9_rl_admission_recheck.md`。

| 项目 | 状态 | 关键实测数字 |
|---|---|---|
| **A1 严格功率分解** | **DONE** | `P_el = P_rad_all + P_elec_cond + dU/dt + P_other`；300 W 诊断下四结构 `P_rad_all = 300.0 W`、`P(0–3 µm) = 283.58/282.84/283.07/282.52 W`、`band1_share = 0.945/0.943/0.944/0.942`、`P_other = 1.6e-3…5.8e-3 W`；电极导热上界 `10 455 W`（`UNVERIFIED_ELECTRODE_AREA`，模型值 0） |
| **A4 欧姆热单位** | **DONE** | 6/6 PASS：`sum(q_cell) = P_el`（误差 0）、`sum(q_vol)·h³ = P_el`（`−2.95e-16`）、**错误路径 `sum(q_vol)·1` 偏差 `+8.0e9`（正好 `1/h³`，必须不匹配）**、`q_vol == q_cell/h³` 逐点相等、热学入口拒绝 `W_PER_CELL` |
| **B 四层体积台账** | **DONE** | 解析 `294.5243 mm³` / 设计格 `296.400`（`+0.637%`）/ 求解格 `300.000`（`+1.859%`）/ STL 签名体积 `296.4000` 与 `300.0000`（散度定理，水密，坏边 0）。**STL 朝向 bug 已修**（原法线朝内 → 体积为负） |
| **A3+C 辐射审计** | **BLOCKED**（按设计） | 面积：`raw` 曲面 `+25.7%`/相位 `5.3%`；`subcell` `−0.2%`/**`11.3%`**（0.5 mm）；`coarea` `−12.0%`/`2.5%`。凸体自视 `0.83–1.23%`、逃逸 `0.9963–0.9978`；远场截断 `far_field=200` 与稠密解误差 `0.0000%`；互易性 `4.1e-25`。判定 **`BLOCKED_RADIATION_GEOMETRY`** |
| **P1 100 V 可行性窗口** | **DONE（理论+标定）** | `L_min = 0.865 m`（`η=1`）/ `1.401 m`（`η=0.3`），对应线宽 `0.583/0.459 mm`。实测折叠因子 `0.8889`、逃逸效率 `0.9164`。**设计点 `w=0.5 mm`：`L=1.178 m`、`R=3.774 Ω`、`P@100V=2 650 W`、`T_eq=2 583 °C` → 可行**；`w=0.4 mm→1 920 °C`；`w=0.6 mm→3 287 °C`（不可行）。**可行域是一条窄带**，且该点 `NOT_SOLVED_AS_3D_FIELD` |
| **P2 双目标对照** | **DONE** | 固定功率与官方 100 V 分两张表。100 V 下四形状全部 `OVER_TEMPERATURE`，`U²/R(300 K) = 1.17e8…2.46e8 W`；**`T_max` 置 `null`**（无不动点，迭代温度不是温度） |
| **P4 多分辨率** | **DONE** | `P(0–3 µm)` 排序在 0.5/0.25/0.2 mm **公共结构**上一致；**`T_max` 排序在 0.2 mm 翻转** → 粗网格不能给温度排序 |
| **P5 RL 准入** | **仍为 UNTRAINED** | 具备定义奖励的**形式**（硬约束/电阻/100 V 功率可用），但**有效辐射绝对值不可用**（面积未收敛）、寿命不可用（`EVAP_SIGN` 未澄清）→ **不得启动训练** |
| **CLI / 测试** | **DONE** | 新增 `p9b-unit/volume/power/radiation/feasibility/dual/mesh/report/all`（9 条），总数 50 → **59**；`test_phase9b.py` 22 项，全量 **167 passed / 1 skipped** |

### 两条被撤回的旧结论

1. ~~"几何无法改善有效辐射"~~ —— 只对**固定功率**实验成立（能量守恒把 `P_rad_all` 钉在 300 W）。官方 100 V 下功率是**输出**，`R` 改变即 `P` 改变。正确表述见 `phase9_radiation_objective_audit.md` §3。
2. ~~"40 项验收"~~ —— 实为 **44 项**（`p9-verify` 描述与 README 已修正）。

### 三个终问（证据分级）

1. **能否构造出满足 100 V、等体积、温度与连通性约束的三维结构？**
   `THEORY` + `MEASURED`（部分环节 `VERIFIED`）：能量平衡给出**唯一可行窄带**（`w≈0.5 mm`、`L≈1.18 m`、`R≈3.8 Ω`、`T_eq≈2 583 °C`），折叠因子与逃逸效率在真实三维小块上实测；但**该设计点尚未作为三维场求解**（`NOT_SOLVED_AS_3D_FIELD`），且 `0.5 mm 线宽 + 0.3 mm 间隙`的通用连通路径只做了可行性诊断，**未指定任何一种为最优解**。→ 回答：**必要条件成立，充分条件未验证**。
2. **能否在符合物理守恒的条件下，通过形貌变化提高 0–3 µm 有效出射辐射功率？**
   `THEORY`（守恒层面）+ `NUMERICALLY_UNVERIFIED`（几何层面）：在固定 100 V 下提高 `R` 会降低 `P`，要提高输出必须同时提高**表面积**与**温度**，而两者被 `R = ρL²/V` 与温度上限耦合；固定功率对照证明几何**不能**改变总量（<1%），因此几何的作用必须通过电阻→功率这条链条发生。**当前面积估计器的相位敏感性（11.3%）大于该效应的量级** → 结论只能是"机制上允许，数值上不可判定"。
3. **当前是否具备定义正确 RL 奖励的条件？**
   `NO`（就"可训练"而言）：硬约束、电阻、100 V 功率三类项可用；**有效辐射绝对值不可用**（`BLOCKED_RADIATION_GEOMETRY`）、**温度排序不可用**（0.2 mm 翻转）、**寿命不可用**（`EVAP_SIGN_UNRESOLVED`）。且 `sac_authorised = false` 仍未解除。→ 可以先定义**奖励的形式与约束结构**，**不能**开始训练。

---

## 第九阶段可视化（2026-11-23，`phase9v`：三维结构 / 场 / 离线页面）

> 阶段目标原文：*"在不改变第九阶段物理内核、不启动正式 RL 训练的前提下，建立三维结构可视化模块。"*
> 全部产物：`runs/phase9v/`（图、视频、JSON、`consistency_audit.json`）；流水线 `scripts/phase9_commands.ps1 -V9`；单命令 `python -m naura_topopt p9v-all`（实测 **27.7 s**）。
> 报告：`reports/phase9_visualization.md`（9 节：七状态判定、9b/9v 差异、morph 端点复核、真实历史接口）；单测 `tests/unit/test_phase9v.py`（**53 项**）。

| 项目 | 状态 | 关键实测数字 |
|---|---|---|
| **渲染内核** `render_3d.py` | **DONE** | 纯 matplotlib + NumPy（本机无 pyvista/trimesh）。整数角点合并 → **水密**（坏边 `0`）+ **签名体积逐位等于 `n_cells·h³`**（`solid_cylinder` @ 0.5 mm：1360 面、`300.000000 mm³`、误差 `0.00e+00`）。单位只在 `MM=1e3` 一处换算 |
| **七状态可行性判定** `constraint_status.py` | **DONE** | `solver/thermal/volume/connectivity/electrode/radiation/overall` 分开判。**红线：收敛≠可行** —— `candidate_meander` 100 V 收敛（`R=3.034 Ω`、`P=3295 W`）但 `T_max=3554 K > 3273.15 K`（超 281 K）→ `INFEASIBLE`；`OVER_TEMPERATURE` 判 `VIOLATED` 而非 `UNVERIFIED`；辐射可信度不参与门槛。**4/4 结构 INFEASIBLE，0 个满足官方约束** |
| **形状演化** `p9v-morph` | **DONE（DEMO）** | 48 帧 @0.5 mm，网格 `(16,16,31)`；**每帧连通块恒为 1**；端点精确等于 A/B（几何 hash 比对 `endpoint_check: PASS`）；每帧 label `DEMO / UNCONSTRAINED INTERPOLATION`、逐帧体积与官方 296.400 mm³ 偏差入 manifest；体积不守恒（中段超端点 55%）已声明。`morph.mp4`（PyAV/libx264）、`morph.gif`、48 张 PNG、`morph_manifest.json`（`is_true_optimization_trajectory: false`） |
| **真实设计历史** `p9v-history` | **BLOCKED_NO_REAL_HISTORY** | 无历史文件 → 0 帧、无视频，写 `history_status.json` + `history_BLOCKED.md`。**真实分支已实现**：`schema=naura.history/2`（旧 `phase9v.history/1` 夹具仍可读）+ `provenance.optimiser/run_id` + step 递增 + 每步 `solver_status` 与几何来源，校验通过才渲染（帧间**零插值**），非法 → `BLOCKED_INVALID_HISTORY` 并列全部错误；判定 BLOCKED 时**自动删除上次遗留的历史视频**。配套 `DesignHistoryRecorder`（`history.py`）已为 SAC/BESO 备好：前后几何+hash、reward、accepted/rejected、七状态、`best_feasible` 只晋升可行设计 |
| **9b/9v 一致性审计** `p9v-audit` | **DONE** | `R_9b/R_9v = 3.774/3.034 = 1.2436` 分解为四因子（路径长度²、体积、电阻率取值、fold），恒等式残差 `~0`；差异是 0-D 均匀丝 vs 0.5 mm 三维场解两种模型，**非误差、未改物理参数**。morph 端点独立复核（重采样逐位还原 + 逐帧 `n_cells·h³` 对照声明体积）→ `PASS`。写 `runs/phase9v/consistency_audit.json` |
| **场视图** `p9v-fields` | **DONE** | 4 结构 × 6 面板 × 2 工况 + 4 张转盘 + 1 张横向对比 = **69 图（OK 57 / 占位 12）**，22.1 s。切面取材料最多平面，并列取**中点**（`argmax` 会退回第 0 层夹持面） |
| **无稳态解不画场** | **DONE** | `initial_barrel` / `compare_1` / `compare_2` 官方 100 V 为 `OVER_TEMPERATURE` → 温度/焦耳/辐射面板全部 `NO STEADY STATE SOLUTION` 占位；`structures.json` 对应 `power_W`/`R_Ohm`/`P_band1_W` 一律 `null`（**修正**：此前曾写出 `2.46e8 W` 这一发散迭代值） |
| **离线页面** `p9v-html` | **DONE** | `runs/phase9v/review.html`：七状态判定表 + 每候选逐项证据卡（体积/偏差/R/P/T_max/辐射可信度）+ 两套体积（0.1 mm 设计格 vs 0.5 mm solve 格）双列数值表；全部相对路径逐个可解析（0 缺失）、4 个原生 JS 转盘、占位图以红字 caption 列出 |
| **CLI / 测试** | **DONE** | 新增 `p9v-morph/history/fields/audit/html/all`（6 条），总数 59 → **65**；`test_phase9v.py` **53 项**（含七状态红线、审计恒等式、history/2 接口、HTML 状态卡回归）；6 条新命令 `--help` 全通过；`phase9_commands.ps1` PARSE_OK（`-V9` 含 audit） |

> **硬区分**：`p9v-morph` 是**演示**（插值，求解器从未从 A 走到 B，每帧盖 `DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY`）；`p9s-history` 渲染的是**真实搜索历史**（`ACTUAL OPTIMIZATION HISTORY`）。两者在文件名、manifest 字段、报告小节、页面文案四处分开。**SAC 仍未训练。**

---

## 第九阶段真实搜索（2026-11-23，`phase9s`：第一条三维拓扑演化链路）

> 阶段目标：利用已完成的三维物理与可视化系统，实现**第一条真实的三维拓扑优化演化链路**；不预设形貌、不启动正式 SAC。
> 结果：`runs/search3d/`（真实搜索历史与结果）、`runs/phase9v/history.mp4`/`.gif`（**真实动画**）、配置 `configs/search3d.yaml`。

| 项目 | 状态 | 关键实测数字 |
|---|---|---|
| **统一评价** `design_eval.py` | **DONE** | 八项独立状态（solver/electrode/connectivity/equal-volume/steady T/transient T/radiation/lifetime）+ overall。`solver_status=OK` 不等于可行；等体积是 0.1 mm 设计格**整数等式**；辐射与寿命 `UNVERIFIED` → **正式 reward = None** |
| **通用三维动作** `moves3d.py` | **DONE** | `add`/`remove`/`swap`/`redistribute`（连通小组整体平移）；电极 `fixed` 永不改动、六邻域单连通、`swap`/`redistribute` 严格 2400 格守恒；无螺旋/折返/线宽/间距参数 |
| **两级真实搜索** `search3d.py` | **DONE（小规模实测）** | 每候选先跑真实等温电场 PDE（9 ms，`SCREEN_ONLY`），入选候选用完整 100 V 耦合 + 300 W 诊断复评；接受需合法 + 筛选 R 严格提高 + 真实求解不开路。**实测 8 迭代 × 2 候选 = 16 步（8 接受 / 8 拒绝），41 次 PDE，6.86 s**；筛选 R `4.066e-5 → 4.114e-5 Ω`（+1.2%，仅筛选量） |
| **可行候选** | **0 个（如实报告）** | 所有入选候选在官方 100 V 下仍 `ABORTED_OVER_TEMPERATURE`；0.5 mm solve 格体积 300.0 mm³ vs 0.1 mm 官方 296.4 mm³ —— **粗网格不得宣称满足官方要求**；最佳可行结构 `best_feasible = None` |
| **真实历史** `history.json` | **DONE** | `naura.history/2`，每步含前后几何 + hash、动作、`accepted/rejected`、目标、R/P/T_max、体积、连通、求解状态、PDE 次数、累计成本；`geometry_hash` 全序列唯一 |
| **真实动画** `p9s-history` | **DONE** | `runs/phase9v/history.mp4`（PyAV/libx264 229 KB）/ `.gif`（644 KB）/ 16 张帧图 / CSV；manifest `label = ACTUAL OPTIMIZATION HISTORY`、`is_demo_morph = false`。每帧含 R/T 曲线、七项约束状态、PDE 次数与累计成本；`p9v-all` 自动发现这份历史，不再降级为 BLOCKED |
| **CLI / 测试** | **DONE** | 新增 `p9s-search` / `p9s-history`（总 67 条命令）；`test_search3d.py` 12 项 + `test_phase9v.py` 53 项；全量 **234 passed / 2 skipped**（skip 仅为缺 stable_baselines3 与种子无合法重分布动作） |

> **仍需用户本人操作**：大规模三维搜索（`--steps > 40`）、正式 SAC 训练、COMSOL 高保真验证均未在本次执行。剩余不确定性：0.5 mm 网格无法判定 0.1 mm 等体积约束；辐射目标 `BLOCKED_RADIATION_GEOMETRY` / `UNVERIFIED`；瞬态峰值未对本搜索逐候选测量。

## 第九阶段全局探索（2026-11-23，`phase9s2`：真实全局拓扑动作 + SAC 连续动作空间）

> 目标：不靠增加局部随机次数，解决拓扑生成能力不足；不预设螺旋/蛇形/折返，不启动 SAC 训练。
> 产物：`runs/search3d_global/`（真实全局历史 + 动作探针）、`runs/search3d/search_space_audit.json`、
> `runs/phase9v/history.mp4`（`ACTUAL GLOBAL SEARCH HISTORY`）、
> `reports/phase9s2_global_search.md`。

| 项目 | 状态 | 关键实测数字 |
|---|---|---|
| **搜索空间审计** `search_space_audit.py` | **DONE** | 2400 格@0.5 mm=300.000 mm³ vs 296400 格@0.1 mm=296.400 mm³（+1.215%，官方体积在 solve 格为 2371.20 **非整数**）；D8 包络 = `ENVELOPE_UNVERIFIED`；初始件 80 并联通道、3D excess≈0、BFS 测地=直线；局部动作 ≤4 格/步；删一层 → 2 连通块被拒 |
| **全局动作** `global_moves3d.py` | **DONE** | 6 种：大区域重分布 / 通路延伸 / 曲线重连 / 截面改变 / 多尺度 / 隐式场；原子性保持电极固定 + 2400 格整数守恒 + 单连通；`shortcut_flag` 显式报告并联通道变化；规则曲线仅 `_test` 表达能力测试。**实测单步最多移动 1570 格** |
| **可行性优先搜索** `search3d_global.py` | **DONE（短搜索）** | 门槛顺序：电极→连通→等体积→真实等温 PDE→**真实 300 W 诊断 PDE（SCREEN_ONLY 代理）**→100 V 耦合复评；禁止用 300 K 等温功率算伪温度。**实测 12 步（6 接受/6 拒绝）、31 PDE、8.47 s**，筛选 R `4.39e-5 → 1.41e-4 Ω`（仅 SCREEN_ONLY）；0 个官方可行、`best_feasible=None`、100 V 全部 `ABORTED_OVER_TEMPERATURE` |
| **SAC 连续动作接口** `action_space3d.py` | **DONE（未训练）** | RBF 108 维 / local 36 维 / implicit-neural 8 维三种 `z→3D field`；动作参数、场、实体化、hash、修复格数全记录。10 随机动作的不同 hash 数 **7 / 10 / 4**，单动作最多改动 1353–1612 格；不同动作→同结构是阈值投影真实结果，按原样报告 |
| **真实全局动画** | **DONE** | `p9s-history --history runs/search3d_global/history.json`：12 帧、manifest `ACTUAL GLOBAL SEARCH HISTORY`、四项 best（current / accepted current / best SCREEN_ONLY / **best physical feasible = None**）、PDE 次数、累计成本、R/T/成本曲线；与 `DEMO MORPH` 严格分开 |
| **CLI / 测试** | **DONE** | 新增 `p9s-global`（总 68 条命令）；`test_search3d_global.py` 18 项；脚本 `-P9S2`（显式 opt-in，不进 `-All`）；`official_volume_mm3` 单位 bug 修复（原多乘 1e9） |

> **仍未解决**：0.5 mm 求解格不能裁决 0.1 mm 等体积；辐射 0–3 µm 与瞬态/寿命仍 `UNVERIFIED`；
> 官方 100 V 下没有可行结构。大规模全局搜索与正式 SAC 训练由用户在 PowerShell 自行启动。

---

## 第八阶段核心结论（本轮）

> 阶段目标原文：*"建立具有明确工程依据的多热源、多冷源工况族，研究最优材料拓扑的工况依赖性，同时建立固定实体结构的多工况鲁棒优化方案。本轮不得为了提高RL收益而人为调整物理参数。"*
> 全部结果：`runs/phase8/`，流水线 `scripts/phase8_commands.ps1 -All`，交付报告 `reports/phase8_delivery.md`。

| 项目 | 状态 | 说明 |
|---|---|---|
| v3 冻结（任务 2） | **DONE** | `topology/freeze_v3.py` → `runs/phase7/frozen_v3/v3_freeze.json`：配置文本、六掩膜、四网格复制映射、物理常数、第七阶段报告与 artifact 全部哈希。**v3 未被修改**，八项诊断重跑无回归 |
| v4 几何（任务 2） | **DONE** | `geometry/demo_2d_v4.py`，`GEOMETRY_VERSION = demo_2d_v4_three_die_dual_sink`。31×21 晶格（4 mm）、3 die 槽 ×40 mm²、总 1.5 W、厚度 5 mm、`k_solid=180 / k_void=0.2`、`T_coolant=300 K`、`h_nom=4000 W/m²K`、每侧冷板 4 cm²、设计域 387 节点、体分上限 0.15。**修掉 v3 缺陷**：v3 的 trench 落在载体框内（`trench & ~fixed_solid` 为空），两颗 die 被 4 mm 实心载板短路；v4 显式从载体中减去隔离缝 |
| 冷却边界改造（任务 4） | **DONE** | 冷板由 v3 的 Dirichlet 钉点改为 **per-node Robin 组**：`g_total = h·A_wall` 按该面节点数均分，`Σg ≡ h·A` 任意网格恒等。全模型**没有一处 Dirichlet 钉点**；冷源关闭时该侧不施加任何边界 |
| 18 项物理审计（任务 5） | **DONE** | `physics/audit_v4.py` → `PHYSICALLY SOUND`，**18/18 PASS**（P1–P8 沿用第七阶段同一把尺子 + W1–W10）。几何哈希 `f80ff3b6e7746cd1` |
| 工况族（任务 3/4） | **DONE** | `physics/cases_v4.py`：**15 个冻结工况**。A 族 8 个（总功率恒 1.5 W，只有空间分布变）、B 族 3 个（分布不变，总功率 0.75/1.125/2.25 W）、C 族 4 个（负载恒 0.5/0.5/0.5 W，只有冷源变）。`check_families()` 代码强制三族分离；`load_splits()` 出现重复 ID 即抛错 |
| Train/Val/Test 隔离（任务 5） | **DONE** | `train 7 / validation 3 / test_id 2 / test_ood 3`，工况哈希 `d5b81a2ff7ff469d`，每工况固定 ID/配置/种子/哈希 |
| 单工况六方法对比（任务 6） | **DONE** | `topology/caseopt_v4.py`：15 工况 × 9 方法类（0-PDE 规则族 / SIMP-MMA / Robust-SIMP / BESO / MultiStart-BESO / CMA-ES-RBF / VolMatched-Random / reference），各 554 次 PDE、3.7 s。最佳方法因工况而异：A4-ends→CMA-ES-RBF 1.739 K、A3-center→SIMP-MMA 3.127 K、C1-left-only→MultiStart-BESO 5.584 K |
| `layout_gain` | **DONE** | 中位数 0.187 K，范围 0.081–0.623 K；**新增对照 `optimiser_spread` 中位数 0.236 K → 选对优化器比选对布局更值钱** |
| 交叉性能矩阵（任务 7） | **DONE** | `topology/topo_diff_v4.py`：`J[i][j]` = 第 i 工况最优结构在第 j 工况重算。**最大遗憾 4.184 K（A1-left → C2-right-only），配对不确定度 0.0495 K，比值 84.6 → RESOLVED**。平均非对角遗憾 0.402 K，平均 IoU 0.528 |
| 通用布局的代价 | **DONE** | 最佳单一布局：平均遗憾 0.206 K、**最大遗憾 0.806 K**。代价集中在一个跨族配对上（主通路被接到已关闭的冷板），不是普遍存在 |
| 多工况鲁棒优化（任务 8） | **DONE** | `topology/robust_v4.py`，五种聚合（均值/最差 J，K）：`mean 2.8710/5.9721`、`max 2.9562/5.6217`、`norm_mean 2.8522/6.2435`、`norm_max 2.8862/6.3826`、`constrained 2.9562/5.6217`。全部 `all_feasible=True`、能量不平衡 <5e-11、体分 0.1473、应力 61–81 MPa、位移 10.9–12.0 µm |
| 鲁棒搜索的三个缺陷与修复 | **DONE** | ① `room` 在删除前计算 → 起点已达上限时交换退化为纯删除（6.239→8.048 K）；② 无灵敏度空间平滑 → 相邻空位与死角空位同分，插入位置错（单点插入被谐平均界面扼杀，实测变化 <1e-4 K），改为圆锥滤波 + 成对单点交换 + 每对真实多工况评分后 6.239→5.666 K；③ `norm_*` 子梯度仍按绝对值选最差工况 → `norm_max` 退化成 C1-only 优化 |
| `constrained` 模式 | **DONE** | 约束在**每个候选**上强制 `max_s J_s ≤ (1+ε)·best_max`（ε=2 %），不是事后检查 |
| 专用 vs 通用（任务 9） | **DONE** | 方案 A 逐工况最优 vs 方案 B 单块固定，见 `reports/phase8_robust_optimization.md` §5。**明确声明：为每个工况重新生成实体结构 ≠ 在线控制** |
| 网格与成对误差（任务 11） | **DONE** | `physics/mesh_v4.py`：30/60/120/240 cells 四级；成对差值用**差值自身**的 Richardson 残差作误差棒（`full−rule = −1.1794 K`，unc 0.0015，比值 765 → RESOLVED）。体分四级完全不变；节点定义面积比恒为 64 = (240/30)²（离散固有性质，已披露） |
| RL 准入复评（任务 10） | **DONE** | `rl/admission_v4.py`：C1–C5 全部改为**尺度无关**。`C1 PASS`（比值 84.6）、`C4 PASS`（IoU 0.528 + 比值 8.1）、`C2 FAIL`（5/15 工况的增益超过噪声 5 倍）、`C3 FAIL`（设计域仅 **14.0 %** 节点有 >1 % 灵敏度）、`C5 FAIL`（单次求解 **16 ms**）→ **2/5 PASS，判定 `RL UNNECESSARY`，`sac_authorised=false`** |
| C2 判据修订（不掺水） | **DONE** | 第七阶段 C2 为 `J_rule − J_opt > 5 K`，该值在 v2（数百 K）上标定，在 v4（1.2–6.2 K）上**构造性不可达**。改为 `增益/不确定度 > 5` 且 `增益/J > 2 %`。同一轮里 **C5 仍按实测 16 ms 判 FAIL** —— 若只为拿 PASS，C5 会被一起放宽，它没有 |
| 八项价值检查（任务 10） | **DONE** | ①拓扑确有差异但幅度有限；②设计重心与热源重心 `r=0.833`（一维规律）；③0-PDE 规则离最优中位数 0.187 K；④经典路线 554 PDE / 3.7 s；⑤PCA 需 **7** 个主成分才到 90 %（并非低维）；⑥24 维 RBF 动作空间离最优中位数 0.041 K（表达力足够）；⑦**v4 未接入任何 RL 环境 → UNVERIFIED**；⑧单块布局已把最差遗憾压到 0.806 K |
| 图表与报告（任务 12） | **DONE** | `visualization/phase8_figures.py` + `phase8_report.py`：**11 张图、6 份报告**，数值全部从 `runs/phase8/*.json` 读出，缺失即写 `DATA UNAVAILABLE`，无手工填写 |
| CLI | **DONE** | 新增 9 条命令：`freeze-v3 / v4-audit / v4-cases / v4-caseopt / v4-cross / v4-robust / v4-mesh / v4-admission / render-phase8`；命令总数 30 → **39**，全部 `--help` 通过 |
| 测试 | **DONE** | 104 passed / 1 skipped → **137 passed / 1 skipped**（新增 `tests/unit/test_phase8.py` 33 项），`validate 11/11 PASS`，`compileall OK`，`phase8_commands.ps1 PARSE_OK` |

### 第八阶段五问（全部基于真实数值）

1. **不同热源位置是否产生显著不同的最优拓扑？** 是，但幅度有限（平均非对角 IoU 0.528；设计重心随热源重心移动，`r=0.833`，几乎一维的规律）。
2. **冷源切换是否改变最优导热路径？** 是，而且是本轮最强变化：A1 的最优结构放进 C2 遗憾 4.184 K（比值 84.6 → RESOLVED），原因是主通路被接到了关闭的冷板。
3. **一块固定实体能否兼顾所有工况？** 能，代价很小：最佳单一布局平均遗憾 0.206 K、最差 0.806 K。
4. **工况专用优化相对通用布局有多大收益？** 每工况平均 0.249 K（0.081–0.623 K），而同一工况内换个优化器就有 0.236 K 差异。
5. **这些任务是否真正需要强化学习？** 不需要。`RL UNNECESSARY`，`sac_authorised=false`；三条独立理由见 `reports/phase8_rl_admission.md`。

### 第八阶段新增的硬约束（已写入 AGENTS.md 41–50）

冷源切换只能通过实际边界参数（Robin 的 `h`），不得在无冷却接口处施加固定温度；`Σg = h·A` 必须网格不变，禁止逐节点 `h·hy·t`；位置族（A）与功率族（B）不得混在同一实验里当作"布局效应"；单点离散插入在谐平均界面上近乎无效，插入排序必须先做灵敏度空间平滑；`norm_*` 的子梯度必须作用在归一化值上；`room` 必须在删除之后计算；左右差异小于实测不对称底噪（0.036/0.059/0.074 K @60/120/240）不得称为真实差异；绝对温度不得跨结构直接当差值用；准入判据必须是比值/分数/时间，禁止绝对温度阈值；`sac_authorised` 只能由 `v4-admission` 置为 true，当前为 false。

## 第七阶段核心结论（历史）

> 阶段目标原文：*"建立物理合理、数值稳定、存在可验证非平凡布局优化空间的 v3 温控拓扑优化问题，并评估它是否值得投入强化学习训练。不得以人为制造更大的优化收益作为模型构造目标。"*
> 全部结果：`runs/p7_probe/phase7/`，流水线脚本 `scripts/phase7_commands.ps1`，交付报告 `reports/phase7_delivery.md`。

| 项目 | 状态 | 说明 |
|---|---|---|
| v2 基准冻结（任务 1） | **DONE** | `topology/freeze_v2.py` 写 `runs/p7_probe/frozen/v2/phase7_v2_freeze_v1-4e55aaa720229129/`（配置/几何/物理/求解器/掩膜/设计/日志/MANIFEST 全文件 sha256，置只读）。**未覆盖 v2 任何产物** |
| v2 八项物理诊断 | **2 FAIL / 6 PASS** | **P1 FAIL**：对流 41 节点与 Dirichlet 冷板完全重合且 `T_cold = T_ambient = 300 K` → 换热量恒为 `0 W`，v2 实为纯导热；**P3 FAIL**：`nx=21…161` 注入功率 `2.314/1.821/1.667/1.591/1.517/1.480 W`，相对散布 **36.1 %**（出厂配置未开 `source_area_weighting`）。P2/P4–P8 PASS（界面调和平均 `0.3996`，算术平均高估 **225.5×**） |
| v3 物理场景（任务 2） | **DONE** | `geometry/demo_2d_v3.py` + `physics/model_v3.py`：双 die 各 `80 mm²`、每 die `0.75 W`（`0.9375 W/cm²`）、总 `1.5 W`；右侧全高冷墙（Dirichlet 300 K，`640 mm²`）；底板/器件带/凸台/风道为必保机械连接区；沟槽 `32 mm²` + 隔断 `128 mm²` + 间隙 `16 mm²` 为不可填充障碍；设计域 `i=1..27 × j=4..19`（`6240 mm²`，**377 自由节点**）；工作表面 = die 顶面 `y=12 mm`，与设计域逐行相邻。材料参数全部显式：`k_solid=180 / k_void=0.2 W/(m·K)`（静空气，**非真空**）、`E=170 GPa`、`ν=0.28`、`α=2.3e−5 /K`、`ρ=2320 kg/m³`、`T∈[233, 423] K` |
| 设计表示 = 晶格场 | **DONE** | 设计恒为 `31×21 = 651` 个节点密度，永不离开 4 mm 晶格；所有评价网格是晶格的**精确整数节点复制**（`replicate_lattice`，非插值、非阈值）。**禁止最近邻上采样 + 阈值**（任务 4 硬约束） |
| 15 项物理审计（任务 1+2） | **DONE** | `physics/audit_v3.py` → `PHYSICALLY SOUND for the 15 audited invariants`（15/15 PASS）。几何哈希 `09f88b776f9696ad`。含 P1–P8 与 V1 每 die 连通冷板、V2 整数细化、V3 功率比实现、V4 功率缩放实现、**V6 六掩膜 × 四网格逐位相等**、**V7 离散实体面积 O(h) 收敛（主动披露不隐藏）** |
| 能量与载荷守恒 | **DONE** | 4 级网格 × 3 设计能量相对不平衡 `< 1.3e−10`；4 级网格注入功率**逐位相同** `1.5000000000 W` |
| 目标与约束固定（任务 3） | **DONE** | 对照前冻结：主目标 `J_hotspot = max(T_working_surface) − T_cold`；`R_th = (T_ref − T_cold)/Q_total`，`T_ref` 显式取工作表面最大值节点（mean/max 分列不混用）；`J_uniform` 仅诊断；5 类约束（不均匀性/材料用量/最大热应力/最大位移/连通性与最小尺寸）。**未按结果反向修改** |
| 四级嵌套网格（任务 4） | **DONE** | `30/60/120/240` cells → `31×21 / 61×41 / 121×81 / 241×161`（4/2/1/0.5 mm）。绝对收敛为一阶 `q=1.09/1.20/1.14`，`T∞` 见下表；成因定位为离散体积的 `O(h)` 周长项（离散面积 `8736→8548→8457→8412 mm²`，线性极限 `8434.6`，粗网格高估 `3.57 %`），**对全部设计同向**。排序四级完全一致（`ranking_stable` 全 True） |
| **双误差棒** | **DONE** | 跨形状大差异对 `0.0984 K`（`Original−Full-Solid`，`q=1.066`）；同体分近形对 `0.0091 K`（`layout_gain` 差值自身，`q=1.131`）。**任何"差异已分辨"的断言必须针对被比较的那一对** |
| 强基准 19 方法（任务 5） | **DONE** | `topology/bench_v3.py` + `topology/heuristics_v3.py`：14 条规则全部 **0 次 PDE**、全部在**同一 1 mm 评价网格**上评分；搜索网格 2 mm / 评价网格 1 mm 分离；cap（上限）与 fixed（等体分）两类实验均实现。**`H11-full-solid` 体分 1.000 判 FAIL，不作为拓扑优化成功证据** |
| 收益分解（任务 6） | **DONE** | `topology/layout_v3.py` 六级阶梯**全部 `match_volume` 到体分 0.1512**：连通性 `1.8445 K`（48.4 %）、通路数量 `0.1528`（4.0 %）、宽长分配 `1.0316`（27.1 %）、规则形状 `0.4012`（10.5 %）、**真正拓扑 `0.3831`（10.0 %）**，合计 `3.8133 K`。连通块消融：唯一 57 节点块 → **有效导热通路数 = 1** |
| `gain / uncertainty` | **DONE** | `layout_gain = 0.3831 K`、`unc = 0.0091 K`、**ratio = 41.96 → RESOLVED**；总收益 `3.8133 / 0.0737 = 51.76` |
| 体分归因 | **DONE** | `cap 0.10/0.15/0.20/0.30 → 5.9669/5.4426/4.9323/4.7221 K`，斜率 **`7.954 K/单位体分`**；`cap 0.10→0.30` 换 `1.24 K`，**是布局收益的 3.2 倍** → 所有对比必须体分匹配 |
| 多工况（任务 7 新增诊断） | **DONE** | `topology/conditions_v3.py`：功率比 `0.25/0.5/1.0/2.0/4.0`（扫 16 倍）交叉评价矩阵。最大跨工况惩罚 `0.0465 K`（相对 `0.78 %`），`unc=0.0017 K` → **统计可分、工程不可分** → `distinct_layout_needed = False`；最优布局 Hamming 最大 `6/377` 节点（1.59 %）。BESO 灵敏度：`median=0`、`max=0.1280`、**78.8 % 节点低于最大值的 1 %**（另一工况 78.5 %，结论稳定） |
| RL 准入 C1–C5（任务 7） | **DONE（不放行）** | `rl/admission_v3.py`：C1 **PASS**（`41.96 > 5`）；C2 **FAIL**（`0.384 K < 5 K`，相对 7.1 %，阈值冻结不改）；C3 **FAIL**（`median/max = 0`）；C4 **FAIL**（`0.0465 K`）；C5 **FAIL**（`14.2 ms`、预算 195）。**总体 PARTIAL（1/5），`sac_authorised = false`，未启动任何训练** |
| 三项结构检查 | **2 PASS / 1 FAIL** | 动作空间 **PASS**（24 维 RBF 空间里 CMA-ES 拿到全局最优，`gap_to_best = 0.0` → 表征能力不是瓶颈）；奖励来源 **PASS**（`SolidTopOptEnv`，二值化 + 连通修补 + 真实 PDE 后才算奖励）；**训练/评价一致性 FAIL**（`solver_from_config()` 仍构造 v1 几何，v3 未接入任何 env） |
| 图表（任务 8） | **DONE** | `visualization/phase7_figures.py` 12 张 + `scripts/render_phase7.py` 纯读产物重绘，缺失标 `DATA UNAVAILABLE` |
| 交付报告（任务 8） | **DONE** | `phase7_physical_definition / phase7_mesh_convergence / phase7_baseline_comparison / phase7_layout_opportunity / phase7_rl_admission / phase7_delivery` 六份 |
| 新 CLI 命令（任务 9） | **DONE** | 新增 `freeze-v2`、`v3-audit`、`v3-mesh`、`v3-bench`、`v3-layout`、`v3-conditions`、`v3-admission`（**共 39 命令**），全部支持 `--help/--config/--seed/--output/--dry-run/--max-evals`。**未创建功能重复的 runner**，全部复用 `UnifiedEvaluator` 与统一求解器 |
| 测试（任务 11） | **DONE** | `tests/unit/test_phase7.py` 19 项；全量 **137 passed / 1 skipped**（skip 因缺 `stable_baselines3`）；`validate` 11/11 PASS；39 命令 `--help` 全通；`compileall` OK；`phase7_commands.ps1` PARSE_OK |

**四级网格绝对收敛（hotspot rise，K）**

| 设计 | 4 mm | 2 mm | 1 mm | 0.5 mm | q | T∞ | 1 mm 误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 9.2830 | 9.0024 | 8.8717 | 8.8093 | 1.092 | 8.7550 | +0.0543（0.61 %） |
| Full-Solid | 2.6792 | 2.6235 | 2.5994 | 2.5888 | 1.202 | 2.5807 | +0.0081（0.31 %） |
| H8-stepped-slab | 5.6437 | 5.5048 | 5.4426 | 5.4136 | 1.142 | 5.3902 | +0.0234（0.43 %） |

**19 方法基准（1 mm 网格，cap_design = 0.15）**

| 方法 | 类别 | `J` [K] | 体分 | vs 最优规则 | PDE | 可行 |
|---|---|---:|---:|---:|---:|---|
| H11-full-solid | 参考 | 2.599 | 1.000 | +2.843 | 0 | **FAIL**（超体分） |
| CMA-ES-RBF | 低维 | **5.058** | 0.151 | +0.384 | 247 | PASS |
| MultiStart-BESO | 离散 | 5.099 | 0.149 | +0.343 | 543 | PASS |
| SIMP-MMA | 连续 | 5.143 | 0.149 | +0.299 | 45 | PASS |
| Robust-SIMP | 连续 | 5.218 | 0.138 | +0.225 | 45 | PASS |
| BESO | 离散 | 5.262 | 0.133 | +0.181 | 724 | PASS |
| **H8-stepped-slab** | **规则** | **5.443** | 0.133 | 0 | **0** | PASS |
| H7-slab-fit | 规则 | 5.831 | 0.127 | −0.388 | 0 | PASS |
| H10-trunk-w2/w3 | 规则 | 5.884 | 0.111 | −0.442 | 0 | PASS |
| H9-slab-plus-riser | 规则 | 6.824 | 0.125 | −1.381 | 0 | PASS |
| H2/H3 | 规则 | 6.899 | 0.056 | −1.456 | 0 | PASS |
| H5-dogleg | 规则 | 7.001 | 0.111 | −1.558 | 0 | PASS |
| H4-L-route | 规则 | 7.070 | 0.101 | −1.627 | 0 | PASS |
| H1-trace-die2 | 规则 | 7.120 | 0.037 | −1.678 | 0 | PASS |
| H6-Y-branch | 规则 | 8.659 | 0.093 | −3.216 | 0 | PASS |
| VolMatched-Random | 对照 | 8.786 | 0.149 | −3.344 | 3 | PASS |
| H0-original | 规则 | 8.872 | 0.000 | −3.429 | 0 | PASS |

`layout_gain = 0.3842 K`（基准层：最强规则 `H8` 按原生体分 0.1326 评分 `5.4426` − 最强优化器 `5.0584`）。阶梯层把 `H8` 用 `match_volume` 拉到与优化器相同的体分 `0.1512` 后重新评分为 `5.4415`，故阶梯口径的 `真正拓扑收益 = 0.3831 K`；两者是同一量的两种取法，差 `0.001 K`（0.3 %），`gain/unc` 分别为 `41.96`（0.3831 口径，即准入判据 C1 引用值）与 `42.09`，结论一致。`optimiser_spread = 0.2036 K`（5 个严肃优化器全挤在 0.204 K 内）。`SIMP-MMA` 连续 `5.4522` / 二值 `5.1271`，`binary_structure_loss = −0.3251 K`（**二值化后反而更好**）。`BESO` 从 H8 出发 8 次交换 `5.5048 → 5.3153`。

> **五个必答问题（第七阶段）**：① v3 物理模型**可靠**（15/15 审计 PASS，唯一披露项是离散体积 `O(h)` 偏差，同向且不影响排序）；② 不同布局**确实**导致显著不同性能（同体分跨度 `8.87→5.06 K`，43 %），但最优布局自由度很低（**1 维厚度分配、1 条有效通路**）；③ 复杂优化**优于**简单启发式，优势**数值确定（42× 误差棒）但工程很小（7.1 %）**，5 个优化器之间仅差 0.204 K；④ 不同热负载工况**不需要**不同布局（最大惩罚 0.78 %）；⑤ **现在不值得训练 RL**——`sac_authorised = false`，且 v3 尚未接入任何 env（训练目标 ≠ 评价目标）。详见 `reports/phase7_delivery.md` §0–§1。

## 第六阶段核心结论（历史）

| 项目 | 状态 | 说明 |
|---|---|---|
| 网格一致性审计 | **DONE** | 建立嵌套网格族 21×15/41×29/61×43/81×57/121×85/161×113（粗节点是细节点子集）；A0–A3 消融证明 21↔41 的 28.7 K 差异**不是离散误差**：主因是 3.2 mm 固定环被粗网格打散（21×15 仅 3 个不连通分量）、热源与设计域重叠（0/17/390 节点）、载荷节点计数漂移 12.4%、评估窗口行数 1/2/4/7/9 漂移；见 `reports/phase6_mesh_convergence.md` |
| **顶面对流边界 bug（决定性）** | **FIXED** | `np.flatnonzero(idx[-1,:])` 返回切片内偏移 → 对流行落在第 0 行 Dirichlet 行，`h·A·(T−T∞)≡0`，**阶段 1–5 全部结果等价于对流关闭**。修复为 `idx[-1,:].ravel()`，新增 `physics.legacy_convection_row0` 回溯开关 + 双向回归测试 |
| 传热机理审计 | **DONE** | v1 评估面在空腔内、非材料界面、不可优化；v2 评估面 = 芯片顶面（真实界面、与设计域相邻）。v2 热量 100% 穿越设计域，`R_th=476.24 K/W`。`k_void` 扫描 5 个数量级证明 `R_th ∝ 1/k_void` → **void 是低导热且是主热阻，不是绝热**；见 `reports/phase6_thermal_mechanism.md` |
| 目标函数可行性 | **DONE** | `J_target` 是"答案旋钮"（动态范围 v1 1.66 K / v2 65.21 K，改 target 就翻转最优体分数）；`J_uniform` 在 v2 不可用（动态范围 0.0076 K，低于离散误差）；`J_excess`（=R_th·Q）可用。推荐 `min mean(T_chip)`；见 `reports/phase6_objective_feasibility.md` |
| 设计域与约束重构 | **DONE** | 约束代码形式是**上限** `g≤0`，但 `SimpMmaOptimizer.volume()` 用设计域口径、`SolidSearch`/`UnifiedEvaluator` 用全场口径 → v1 上限从未生效（遗留 L1）。新增 `geometry/demo_2d_v2.py`：热源恒为实体、设计域与源/冷板逐行相邻、最薄特征 ≥3 单元、面积加权 Q=0.137143 W 网格无关 |
| v2 统一基准 | **DONE** | 8 方法同预算（61×43，cap_design=0.15 ⇒ cap_full=0.2237）：**Original 365.31 K → 最优 300.99 K（−64.33 K / −17.6%）**，首次出现"优化显著优于 Original"；2× 细化（121×85）下 7 个二值结构最大漂移 1.72 K、**前四名顺序不变**；见 `reports/phase6_v2_benchmark.md` |
| 阶段五结论 | **作废** | "Original 支配所有优化结构"是对流边界失效 + 几何碎裂的产物，已用回归测试双向钉住 |
| 新 CLI 命令 | **DONE** | 新增 `mesh-study`、`thermal-audit`、`objective-study`、`v2-bench`（**共 23 命令**） |
| 图表 | **DONE** | `figures/phase6/*` 8 张（网格收敛、几何一致性、温度场+热流×2、目标扫描、布局余量、基准对照、设计对比） |
| 交付报告 | **DONE** | `reports/phase6_delivery.md`（六项任务清单 + 四问回答 + 7 项遗留 + 阶段七准入判据 C1–C5） |

> **四个终问回答**：① 原模型数值**不可靠**（对流 bug + 几何碎裂 + 载荷/泛函漂移，非离散误差）；② 目标函数**部分**有物理意义（`J_excess` 有，`J_target`/`J_uniform` 无）；③ 修正后**有**可验证改善空间（−64.33 K，2× 细化稳定），但 95% 收益来自"有没有通路"、仅 5% 来自"怎么摆"；④ 当前 v2 模型**不建议**直接投产 RL（判据 C1/C2/C3/C5 均不满足），需先构造布局自由度真实存在的 v3 问题。详见 `reports/phase6_delivery.md` §0。


## 第五阶段核心结论（历史）

| 项目 | 状态 | 说明 |
|---|---|---|
| 原始结构主导性审计 | **DONE** | 八项一致性核验全同；Original 二值 RMSE 33.403 K（体分 0.1111，bias +33.4 K，std 0.025 K）为最优可行实体；评估面 11 节点不可优化、设计域加材料单调升温；见 `reports/baseline_dominance_audit.md` |
| 目标数学定义复核 | **DONE** | RMSE 由平均偏差主导（bias/std>10³）；target 320K 在设计域内不可达；体分是上限非等式；连续/二值目标排序冲突；保留原目标 + 对照分析；见 `reports/objective_physics_analysis.md` |
| BESO/离散搜索改进 | **DONE** | `topology/solid_search.py`：Original 起点、多起点、cap（增删）/fixed（等体分）两模式、热源通路保护、停滞检测、最优可行保留、真实 PDE |
| 多起点实验与收益归因 | **DONE** | 5 起点统一预算：全场最优仍 Original 33.40K（SIMP 37.15K、Random 36.51K）；`improvement_vs_original=0.0K`；收益来自初始化非算法/预算；见 `reports/multistart_binary_optimization.md` |
| SAC 环境修复与验收 | **DONE** | 修复 J_reference（真实 Original 二值非虚高 43K）、`start=original`、可变体分、连通性不再注入伪材料、`get_best_feasible`；`verify_solid_env.py` 7/7 PASS；无训练 |
| Volume-Matched 命名修复 | **DONE** | benchmark 中原为 Original 副本，现匹配优化二值体分 0.2794（vs Original 0.1111） |
| 公平对照 A/B 分类 | **DONE** | A 类（同体分）BESO 43.13K 最优；B 类（同上限）Original 33.40K 最优；分开排名；SAC 全 UNTRAINED；见 `reports/phase5_comparison.md` |
| 新 CLI 命令 | **DONE** | 新增 `audit`、`multistart`（19 命令）；含 --help/--config/--output/--dry-run/--seed |
| 测试 | **DONE** | 新增 `test_phase5.py` 8/8 PASS；SAC 环境验收 7/7 PASS；全量回归见文末 |

> **三个终问回答**：优化不如 Original 是物理结构决定（评估面不可优化、目标平均偏差主导、加材料升温）；修复后未找到更优可行二值实体，Original 保留为最佳已知；收益来自正确初始化，非算法/预算。详见 `reports/phase5_delivery.md`。

## 第四阶段核心结论（历史）

| 项目 | 状态 | 说明 |
|---|---|---|
| 严格实体基准 | **DONE** | `baseline` CLI；21×15 实测 FullSolid 19.872 K（体分 0.9873，体积超限 FAIL）、VolumeMatched 43.286 K（0.2794，孤立岛 FAIL）、Original 33.403 K（0.1111，PASS）；见 `reports/phase4_baseline.md` |
| 鲁棒 SIMP 三投影 | **DONE** | 阈值 0.6/0.5/0.4 与体积 0.2666/0.3451/0.4243 顺序一致；活跃分支梯度 FD 误差 <4.2e-4；二值实体 43.428 K（6 iter，DEMO） |
| BESO / 双向离散搜索 | **DONE** | 热伴随灵敏度，体积严格守恒、连通性全部满足；二值 43.436 → 43.134 K（改善 0.302 K / 0.70%，10 PDE）；准确标注 BESO-inspired |
| 实体 RL 环境 | **DONE** | `rl/solid_env.py` + `rl/simp_normalize.py`；动作→滤波→投影→固定区→体积修复→二值化→连通性→真实 PDE；奖励来自二值实体；机械 UNKNOWN 不 PASS；工况冻结无泄漏 |
| SAC 实体混合系统 | **DONE（SAC 轨 BLOCKED）** | `hybrid --solid`；无 checkpoint → SAC UNTRAINED/BLOCKED，Random Search+局部优化独立轨；实测 16.822→12.521 K，PDE 4/89/6，DEMO_FEM_ONLY |
| 公平跨工况基准 | **DONE（DEMO）** | 14 方法 × 4 类工况 × 56 runs；BESO 训练 43.13 K / 未见 43.60 K 为实体方法最优；SAC 三轨全 UNTRAINED；训练成本摊销表；见 `reports/benchmark_fairness.md` |
| 训练日志字段 | **DONE** | `rl/train.py` 记录 episode/reward/binary RMSE/best feasible/actor/critic/entropy/lr/buffer/GPU/CPU/PDE/速度/ETA/checkpoint |
| 图表与报告 | **DONE** | 12 类图（缺数据 DATA UNAVAILABLE，SAC 无伪造曲线）；6 份第四阶段报告 |
| 测试 | **DONE** | pytest 64 PASS + 1 SKIP（缺 SB3）；validate 11/11；新增 `test_phase4.py` 13 项；compileall OK；17 命令 --help 全过 |

## 第三阶段核心结论（历史）

| 项目 | 状态 | 说明 |
|---|---|---|
| 二值结构优化与损失分析 | **DONE** | 中间密度 16.1%/10.1%；beta/阈值/延续策略敏感性扫描；体积保持修复+二值域局部交换；连续 31.345 K → 二值 54.159 K（损失 22.814 K），修复 54.095 K；见 `reports/binary_structure_loss.md` |
| MMA 实现核验 | **DONE** | 判定为单侧固定渐近线 CCSA 变体（非标准 MMA）；一阶一致性误差 3e-10；3 独立基准 + SLSQP 对照可行/有界；新增双侧参考 oracle；保留原回归；见 `reports/mma_correctness.md` |
| PyTorch/CUDA 环境 | **PARTIAL（torch 未装）** | 实测 Python 3.12.10 + RTX 5070 Ti/驱动 591.86；torch/SB3 未安装；单次限时安装 + 离线 wheel 方案；见 `docs/RL_SETUP.md` |
| SAC readiness 手动测试 | **DONE** | CUDA 不可用标 PARTIAL、GPU 策略 device 校验、checkpoint 存读、loss 曲线；无 torch 实测 BLOCKED 退出码 3，不伪造 |
| 真实 SAC 与基准隔离 | **DONE** | 无 checkpoint → SAC/SAC+MMA 标 UNTRAINED+SKIP；Random Search 独立基线；成本含训练预算/局部优化，未知标 null；训练/未见工况保留 |
| 测试 | **DONE** | pytest 51 PASS + 1 SKIP（缺 SB3）；validate 11/11；compileall OK；14 命令 --help 全过 |

## 第二阶段核心结论（历史）

| 项目 | 状态 | 说明 |
|---|---|---|
| 全工程代码审计 | **DONE** | 逐行审查 40 模块，11 项问题记录与修复见 `reports/code_audit.md` |
| 优化目标 11 K/43 K 不一致 | **DONE（已修复）** | 根因=跨延续阶段不可比目标选 best；统一评价后 best==重评（31.2049 K），见 `reports/objective_consistency.md` |
| 统一候选评价协议 | **DONE** | `physics/evaluation.py`：固定 p_eval/beta_eval，连续场+二值场真实重解，UNKNOWN 不伪造 |
| 热–结构 FEM | **DONE（DEMO 验证）** | `physics/mechanics.py` CST 线弹性热应力，5 项物理验证通过；材料 DEMO，未高保真确认 |
| RL 动作/状态/奖励/终止审计 | **DONE** | 修 obs_dim 越界、接力学应力、终止奖励防刷；实测防刷有效 |
| 公平基准 | **DONE** | 全 PDE 计数、SAC checkpoint 策略、多工况泛化差距、统一可行性 |
| 混合排行榜跨阶段比较 | **DONE（已修复）** | 改用 post-MMA 统一评价排序，高保真确认显式标记 |
| COMSOL 接口整改 | **BLOCKED（授权 UNVERIFIED）** | 接口代码+8 步验证脚本 DONE；不修改/不绕过许可，见 `reports/comsol_integration.md` |
| SAC 真实训练链路 | **PARTIAL（torch 下载中）** | 验证脚本+安装方案 DONE；待 torch 装完运行 `scripts/verify_rl_readiness.py` |

## 已完成模块（P0，Python-only 可运行）

| 模块 | 状态 | 说明 |
|---|---|---|
| 目录结构与配置 | DONE | configs/*.yaml + pydantic v2，全参数化 |
| 统一 CLI（39 命令） | DONE | 全部 --help，--config/--seed/--output/--device/--dry-run/--max-evals/-v；第七阶段新增 freeze-v2…v3-admission；**第八阶段新增 freeze-v3、v4-audit、v4-cases、v4-caseopt、v4-cross、v4-robust、v4-mesh、v4-admission、render-phase8** |
| DEMO 几何 | DONE | v1 `demo_2d.py` + v2 `demo_2d_v2.py` + v3 `demo_2d_v3.py`（双热源、右侧全高冷墙）+ **v4 `demo_2d_v4.py`**（三 die、双可切换 Robin 冷板、隔离缝、镜像障碍组、`describe_v4()`/`mirror_check()`/`wall_groups()`）；`describe_geometry()` 不变量审计 |
| 快速热传导求解器 | DONE | FV 谐平均界面导热，Dirichlet/对流/体热源；**面积加权 / 每 die 节点计数分配载荷（网格无关）**；**v4 新增 per-node Robin 边界组（`Σg = h·A` 任意网格恒等，无任何 Dirichlet 钉点）**；`edge_fluxes`/`energy_balance`（含 `robin_by_group_W`）/`flux_profile` 收支诊断；Dirichlet 消元向量化（`241×161` 0.16 s） |
| 物理指标 | DONE | mean/std/range/RMSE/体积分数/约束违反，SI 单位 |
| 伴随梯度 | DONE | 解析伴随 + FD 核对；固定节点梯度已屏蔽 |
| SIMP + MMA | DONE | SIMP/滤波/投影/真正 CCSA-MMA/延续；统一目标选 best |
| 热–结构 FEM | DONE | CST 2D 线弹性、热膨胀、平面应力/应变、von Mises、平衡残差 |
| 统一评价 | DONE | 连续场+二值场真重解，三状态合成 final_feasible |
| 密度后处理 | DONE | 阈值/连通域/孤立删除/最小尺度/开孔/STL |
| Gymnasium 环境 | DONE | RBF 低维参数、obs_dim 修复、可选力学应力、防刷奖励、应力超限终止 |
| SAC 训练入口 | DONE | checkpoint/恢复/评估/CSV+JSONL+TensorBoard/设备检测（**未正式训练**） |
| 代理模型 | DONE | MLP 集成、分组划分、主动学习（**未训练**） |
| 混合优化 | DONE | RL→筛选→MMA→统一评价→COMSOL（BLOCKED 时标注）→统一排行榜 |
| 公平基准 | DONE | 14 方法×4 类工况，统一二值评价、分段 PDE 计数、训练成本摊销 |
| 可视化 | DONE | 学术绘图 + `phase4_figures.py` 12 类图，仅真实数据，缺数据占位 |
| 验证套件 | DONE | PASS/FAIL 机器可读（热学/拓扑/力学/优化）；v3 15 项审计（`audit_v3.py`）；**v4 18 项审计（`audit_v4.py`：P1–P8 + W1–W10）** |
| 报告生成器 | DONE | Markdown+HTML+交付清单；**第八阶段 `phase8_report.py` 从 `runs/phase8/*.json` 生成 6 份报告 + 11 张图，缺数据写 `DATA UNAVAILABLE`** |

## 未完成 / 阻塞模块

| 模块 | 状态 | 原因 |
|---|---|---|
| COMSOL evaluate() 高保真 | **BLOCKED** | MPh 未安装 + 授权 UNVERIFIED（非标准补丁目录） |
| COMSOL 许可证合法性 | **UNVERIFIED** | 检测到 `_SolidSQUAD_` 补丁目录；Codex 不评判/不绕过 |
| 参数化 MPH 完整节点树 | PARTIAL | 官方几何缺失，不冒充官方模型 |
| STEP/CAD 导出 | BLOCKED_CAD_EXPORT | 无 CAD 内核，保留 STL 不改名 |
| 应力高保真确认 | UNVERIFIED | 力学模块有 DEMO 验证，但未与 COMSOL 对照；不判最终可行 |
| 正式 SAC 训练 | **已完成（2026-11-24，见文首）** | 历史条目：早期版本受"用户手动启动"约束；该约束已由规则 103 撤销 |
| 代理模型正式训练 | 未执行 | 不属于本轮三维 SAC 授权范围 |
| 官方赛题输入替换 | BLOCKED | 工作区无官方 PDF/附件/材料/评分表 |
| 官方评分细则 | OFFICIAL_SCORING_UNVERIFIED | 2026-07-02 调整，最新未取得 |
| 全量基准/P3 交付 | PARTIAL | 框架完成，未运行全量（昂贵，用户手动） |
| **v3 接入 RL 环境** | **PARTIAL（缺口）** | `solver_from_config()` 仍构造 v1 几何；v3 的几何/源分组/功率权重/工作表面指标未接入 `SolidTopOptEnv` → 训练目标 ≠ 评价目标 |
| 多工况热源位置/冷源切换 | **DONE（v4）** | `v4-cases` 建立 15 个冻结工况：A 族 8 个位置工况（总功率恒 1.5 W）、B 族 3 个功率工况、C 族 4 个冷源工况；冷源通过 Robin `h` 切换，`h=0` 即不施加边界 |
| v3 二维（非平面）真实 3D | **BLOCKED** | 3D 模型未建立 → C5（单次评价 > 1 s）不可能通过；**v4 实测 16 ms，C5 仍 FAIL** |
| **v4 接入 RL 环境** | **PARTIAL（缺口）** | 与 v3 同一缺口：没有任何 v4 env，准入 Q7 为 UNVERIFIED。由于准入已判 `RL UNNECESSARY`，本阶段**故意不实现** |

## 测试状态（实测，第九阶段可视化）

- **pytest 全量：200 项 PASS，1 SKIP（缺 SB3），0 FAIL**（`python -m pytest tests/unit -q`，14.2 s）
- **验证套件：11/11 PASS**（`python -m naura_topopt validate`）
- **64 个命令 --help 全部通过**（第九阶段可视化新增 `p9v-morph` / `p9v-history` / `p9v-fields` / `p9v-html` / `p9v-all`）
- **`test_phase9v.py` 33 项**：体素表面水密 / 签名体积 == 体素数·h³ / 单格 6 面 / 删一面即不水密 / 表面积 / 米→毫米换算 / 并列切片取中点 / 切片即材料最多平面 / **每帧 morph 单连通** / 端点精确等于 A、B / manifest 自标 DEMO / 全产物落盘 / 无历史 → BLOCKED 且无视频 / 缺失路径 → BLOCKED / 非法 schema → 拒绝 / 缺 status + 乱序 → 拒绝（≥2 错）/ **BLOCKED 会清理上次视频** / 合法历史 → 帧+CSV+manifest（帧间零插值）/ 占位图保留原 key / 无辐射行 → DATA UNAVAILABLE / **发散工况不发布功率** / 5 条命令注册与 --help / morph 与 fields/html 参数落地 / 默认值 48 帧 12 fps / **页面相对路径全部可解析** / 页面同时写明 DEMO 与 BLOCKED / `--html-out` 路径
- **`test_phase9b.py` 22 项**与 `test_phase9.py` 30 项 仍全通过（无回归）
- 全部语法 `compileall` 通过；`phase9_commands.ps1`（含新增 `-V9`）PARSE_OK
- **`test_phase8.py` 33 项**：掩膜分区 / 设计域无源 / 隔离缝为 void / 格域镜像对称 / 复制对齐 / 功率网格不变 / `Σg = h·A` 网格不变 / 无 Dirichlet 钉点 / 关闭冷源无边界 / Robin 位于外表面 / 三族分离 / A 族总功率恒定 / B 族形状恒定 / C 族负载恒定且冷源确有差异 / 划分无泄漏 / 工况哈希稳定 / 族表完整 / 每工况能量闭合 / `R_th ≡ J/Q` / 目标即 hotspot / 五种聚合器 / 归一化子梯度 / 鲁棒搜索单调不增 / 体分与保护区守恒 / 约束模式拒绝超限 / 准入判据尺度无关 / 准入永不授权训练 / 几何哈希随工况变 / IoU 自反与对称 / 启发式 0 PDE 且不碰保护区 / 体分不超上限
- **`test_phase7.py` 19 项**：T01 双热源声明功率 / T01b 功率比与缩放 / T02 右侧冷墙 / T03 分区与无源在设计域 / T04 调和平均界面 / T05 整数细化 / T06 **功率网格不变** / T07 **掩膜精确复制** / T07b **体分网格无关** / T08 hotspot 与 R_th 定义 / T09 多工况边界隔离 / T10 启发式 0 PDE 且同网格 / T11 收益分解可加且体分匹配 / T12 准入拒绝 / T12b 动作空间 / T13 v2 诊断稳定 / T14 v3 审计 15/15 / T15 二值化 / T16 体积换算
- **15 项物理审计全部 PASS**：`PHYSICALLY SOUND for the 15 audited invariants`
- **回归钉死**：`test_phase5.py::test_phase6_convection_bug_explains_original_dominance`（对流 bug 双向）；`test_phase7.py::test_v2_diagnostics_stable`（v2 冻结诊断 2 FAIL / 6 PASS 可复现）
- **可复现性**：`v3-bench` 同 seed 二次运行，19 行 J 逐位相同；`v3-mesh` 四级网格排序 `ranking_stable` 全 True
- 全部语法 `compileall` 通过；`phase7_commands.ps1` 与 **`phase8_commands.ps1`** 均 PARSE_OK

## 已验证的物理问题

稳态热传导 1D 解析基准；热量收支（v1/v2 相对不平衡 ≤1.5e−10，**v3 四级网格 ≤1.3e−10**）；温度单位与有限性；**嵌套网格收敛族与收敛阶拟合**（v2 `q=0.91`；**v3 `q=1.09/1.20/1.14`，成因定位为离散体积 `O(h)` 周长项，粗网格材料多 3.57 %**）；**面积加权体热源的网格无关性**（v2 恒 `0.137143 W`；**v3 四级逐位 `1.5000000000 W`**）；**掩膜跨网格精确复制**（v3 六掩膜 × 四网格逐位相等）；**串联热阻分解与 R_th∝1/k_void（5 个数量级）**；**目标函数动态范围与 argmin 位置**；**布局余量 vs 连通性收益分解**（v2 3.30 K vs 64.66 K；**v3 3.8133 K 中真正拓扑 0.3831 K**）；**`gain / uncertainty` 判据**（41.96 → RESOLVED）；**多工况交叉评价与 Hamming 距离**；**连通块消融与有效通路数**；体积分数；固定区域；滤波守恒与链式；投影梯度；伴随梯度 vs FD（相对误差 2.93e−3）；MMA 单步/约束；无效设计拒绝；**自由热膨胀解析解**；**约束热应力量级**；**平面应变**；**平衡残差**；**统一评价跨算法一致性**；**二值场真实重解**；**奖励防刷**。

## COMSOL 真实运行状态

- 安装检测：COMSOL 6.0 已装（E:\Apps\comsol\COMSOL60），内置 JRE，license.dat 存在
- 接口：`interface_status=BLOCKED`（MPh/JPype 未装）
- 授权：`UNVERIFIED`，检测到非标准补丁目录；未修改/未绕过
- 求解：**未执行任何 COMSOL 计算**，未伪造结果

## RL / 代理 / 高保真 / 几何产物

- RL 是否实际训练：**否**（用户手动；torch/SB3 未安装；**且第七阶段准入判据 C1 PASS / C2–C5 FAIL → 不放行**）
- RL 环境所用物理模型：**v1**（`solver_from_config() → build_geometry(cfg.geometry)`），v3 尚未接入 → `train_eval_consistency = FAIL`
- 代理是否实际训练：**否**
- 高保真验证：**否**（接口 BLOCKED，全部结果 `DEMO_FEM_ONLY`）
- STEP/STL：STL 可生成（二维拉伸 DEMO）；STEP `BLOCKED_CAD_EXPORT`

## 已知问题

### 第八阶段新增

- **L11 左/右不对称是离散复制造成的，尚未消除。** 格域掩膜完全对称（各区域 0 差异），但 `floor(k/s)` 复制使最右列只得到 1 个细节点、最左列 2 个，导致右侧冷板面薄一个节点。实测空设计 A1−A2 差值 `0.036/0.059/0.074 K`（60/120/240 cells）。**曾实现镜像一致映射并否决**：它把节点重分配在中域，使该差值恶化到 `14.5 K`（60 cells）。当前策略是披露数值并把它作为左/右可分辨性的底噪。
- **L12 C3 结构性失败：设计域大部分节点热学上是死的。** 仅 `14.0 %` 的设计节点对目标有 >1 % 的灵敏度。这不是调参问题，要让 C3 有意义必须改设计域（例如让设计域覆盖真正的散热路径），而那是模型变更，不是阈值调整。
- **L13 规则族与优化器的差距中位数（`0.187 K`）小于优化器之间的离散度（`0.236 K`）。** 也就是说在这个问题上"用哪个优化器"比"用哪个布局"影响更大。任何以"最优拓扑"为名的结论都必须同时报告优化器离散度。
- **L14 `constrained` 模式在 ε=2 % 时与 `mean` 结果相同。** 从 `max` 模式的设计出发、在 `(1+2 %)·5.6217 = 5.733 K` 的硬约束下，没有单点交换能同时改善均值并通过该约束。ε 是显式参数（`--eps`），报告了 `satisfied`，没有把它藏起来。

### 第七阶段遗留

1. **体积分数双口径（L1）**：`SimpMmaOptimizer.volume()` 用设计域口径，`SolidSearch.cap` / `UnifiedEvaluator.volume_max` 用全场口径 → v1 体积上限从未真正生效。**v3 已修**：`model_v3.volume_cap_full()` 改为 `(n_fixed + cap·n_design)/n_nodes`（现 `volume_max = 0.3397`，全实体判 FAIL）；v2 在 `full_volume_cap()` 显式换算。**v1 遗留路径未回填**。
2. **可制造性判据缺口（L2，v3 部分修）**：`_manufacturing()` 只惩罚"小于 `min_feature²` 的孤立块"，不检查"是否连通到热源与冷板"。v3 用 `audit_v3` V1（每 die 连通冷板 + 377/377 设计节点可达）与 `layout_v3` 连通块消融在基准层补上，但 `UnifiedEvaluator` 内部仍未内置该判据。
3. torch / SB3 仍未安装（慢速网络下未无限重试）；正式训练需用户按 `docs/RL_SETUP.md` 安装（RTX 5070 Ti 用 cu128）。
4. PowerShell `python`=3.12；WorkBuddy 内置 3.13 不应用于本项目。
5. COMSOL 授权合法性存疑，需用户确认合法授权后方可高保真验证。
6. MMA 渐近线为固定 band 的 CCSA 变体（非自适应收缩），不影响正确性、仅影响收敛速度。
7. 力学材料参数为 DEMO，未高保真对照；`THERMAL_ONLY` 不满足最终可行。
8. **收敛是 1 阶（v3 `q≈1.1`）而非 2 阶（L3）**：节点型 FV 把"由节点定义区域"的体积算成 `n·hx·hy`，多出 `O(h)` 周长项。**绝对温度必须带网格标注**（v3 1 mm：`0.008–0.054 K`，`0.31–0.61 %`）；Δ 值优先，且必须对照**该对设计自身**的误差棒。
9. **`Uniform-Grey` 无法做 2× 细化核对（L4）**：连续密度场在二值细化网格上不可比，已输出 `null` 并剔除排序。
10. **基准最优不唯一（L7）**：MultiStart 与零 PDE 的 Fins-4 差 0.0006 K，排名差 <1 K 的结论不应引用。v3 中同类现象更明确（5 个优化器全在 0.204 K 内）。
11. **`R_th ≡ J_hotspot / Q`（Q = 1.5 W）是恒等式（L8，v3 新增披露）**：二者不能互为独立证据。v3 报告已显式披露；真正独立的工程热阻（含参考点结温）尚未建立。
12. **C2 阈值跨尺度不适用（L9，v3 新增披露）**：C2 的 `5 K` 阈值冻结在 v2 的 `J≈300 K` 尺度上；v3 的 `J≈7–12 K`，`5 K` 几乎是全部目标。因此 C2 同时报出相对值（`7.1 %`）但**不用它通过判据**，阈值保持冻结不改。
13. **启发式必须在评价网格上评分（L10，已修但需牢记）**：首版"最优启发式"在 2 mm 搜索网格上选取，使 `layout_gain` 虚高到 `2.36 K`；改在 1 mm 评价网格上重评（规则 0 PDE，代价可忽略）后降到 `0.383 K`。**任何"优化器 vs 规则"的对照都必须在同一评价网格、同一体分、同一评价器下做。**

## 下一步推荐操作（用户，终端）

```bat
cd .

REM --- 第八阶段完整链（冻结 v3 + 审计 + 工况 + 单工况优化 + 交叉 + 鲁棒 + 网格 + 准入 + 图 + 测试）---
powershell -ExecutionPolicy Bypass -File scripts\phase8_commands.ps1 -All

REM --- 第八阶段分步 ---
powershell -ExecutionPolicy Bypass -File scripts\phase8_commands.ps1 -Audit -Cases
powershell -ExecutionPolicy Bypass -File scripts\phase8_commands.ps1 -CaseOpt -Cross -Robust
powershell -ExecutionPolicy Bypass -File scripts\phase8_commands.ps1 -Mesh -Admission -Render
```

逐条等价写法（任何终端均可）：

```bat
set py=E:\Apps\Python312\python.exe
set out=runs\phase8
%py% -m naura_topopt freeze-v3     --output runs
%py% -m naura_topopt v4-audit      --output %out%
%py% -m naura_topopt v4-cases      --output %out%
%py% -m naura_topopt v4-caseopt    --output %out%
%py% -m naura_topopt v4-cross      --output %out%
%py% -m naura_topopt v4-robust     --output %out%
%py% -m naura_topopt v4-mesh       --output %out%
%py% -m naura_topopt v4-admission  --output %out%
%py% -m naura_topopt render-phase8 --output %out%
```

- `v4-audit` 是**硬门槛**：必须 18/18 PASS，否则后面所有数字量的是离散误差而不是设计。
- 各步实测耗时：caseopt ≈ 55 s、cross ≈ 40 s、robust ≈ 15 s、mesh ≈ 4 s、render ≈ 3 s。

第八阶段变体（值得做的下一轮实验）：

```bat
%py% -m naura_topopt v4-caseopt --output %out%\cap10 --cap 0.10
%py% -m naura_topopt v4-caseopt --output %out%\cap25 --cap 0.25
%py% -m naura_topopt v4-robust  --output %out% --split validation
%py% -m naura_topopt v4-robust  --output %out% --modes max --eps 0.05
%py% -m naura_topopt v4-cross   --output %out% --method SIMP-MMA
%py% -m naura_topopt v4-mesh    --output %out% --ids A1-left C2-right-only
```

历史阶段（保持不变）：`scripts\phase7_commands.ps1`、`phase6_commands.ps1`、`phase3_commands.ps1`。

RL（用户手动；当前判定 `RL UNNECESSARY` → 不放行）：
若将来要重新评估，必须先改变的不是阈值，而是物理问题本身 ——
(1) 让设计域在热学上真正活跃（当前仅 `14.0 %` 的设计节点灵敏度 > 1 %）；
(2) 让单次评价变贵（3D 或 COMSOL；当前 `16 ms`）；
(3) 构造便宜方法够不到的工况族（当前 0-PDE 规则离最优中位数 `0.187 K`）。
见 `reports/phase8_rl_admission.md` §5。

```bat
%py% scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
%py% -m naura_topopt benchmark --config configs\benchmark.yaml
%py% -m naura_topopt hybrid --config configs\sac.yaml --seed 0
%py% -m naura_topopt report
```

COMSOL（需合法授权 + MPh）：

```bat
%py% comsol_models\scripts\verify_comsol_integration.py --output runs\comsol_integration --licence-confirmed
```

---

## Phase 9s3 — 0.1 mm 设计格、高电阻表达与三级电学筛选（完成）

**新模块**：`official3d/multires3d.py`（四级分辨率台账、设计格几何指标、
粗化非物理接触守卫、间隙可解析电阻收敛、间隙感知材料化、储料收缩动作、
独立串联诊断基准）；`official3d/search3d_s3.py`（L1/L2/L3 分层筛选、
六种继承动作设计格审计、三种连续动作接口探针、短规模真实搜索）；
`official3d/phase9s3_report.py`。新增 CLI `p9s3-check/audit/search/all`
（命令总数 72）与 PowerShell `-P9S3`（不在 `-All` 内）。

**实测口径**：设计格 296400 格 / 296.400 mm³，解析圆柱 294.524 mm³，
0.5 mm 格 2400 格 / 300.000 mm³；三者分别记录。0.1 mm 全坯等温 PDE 直接 LU
>300 s → `BLOCKED_COST`；0.2 mm ≈2.3 s；0.5 mm ≈0.01 s。

**关键结果**：六种继承全局动作的迂曲度均≈1、0.2 mm R 增益 ≤1.1×，
不能形成长细串联路径；间隙感知收缩修复可以生成迂曲度 >1、截面显著变窄的
连续路径，串联诊断基准在 0.2 mm 真实 PDE 上得到约 16.7× 增益。
0.5 mm 粗格对窄通道给出拓扑 VETO 或明显不同的 R，禁止用于排序。
短搜索中所有完成 L3 的候选均为 `OVER_TEMPERATURE` → `INFEASIBLE`，
`best_feasible` 保持 `None`，正式 reward 保持 `None`。

**验证**：新增 `tests/unit/test_search3d_s3.py`；全量单测与报告见
`reports/phase9s3_design_lattice.md`。本轮未启动 SAC / COMSOL / 大规模搜索。

## 官方强化学习统一系统（official_rl，完成；SAC 仍未训练）

新增 `src/naura_topopt/official_rl/` 包（18 模块，复用 official3d 物理，零重复求解器）：

- **契约与配置**：`contracts.py`（Signal：value/unit/source/fidelity/converged/valid/uncertainty/mesh_hash/physics_hash + 掩码 + 可信度常量）；`problem_spec.py`（唯一 `official_problem_spec`：28 冻结字段 + 9 项未核实 + 体积三口径 + 版本化评分表 + config/physics hash）。
- **评价与评分**：`evaluation.py`（`OfficialEvaluation` 硬约束 + 性能 + `UNDEFINED_BASELINE` 语义 + 体积守恒映射 + CAD BLOCKED）；`scoring.py`（`OfficialScoreEvaluator` 45/20/15/10/5/5 版本化；官方评分 / 工程目标 / RL 信号三分离；未验证输入不给分）。
- **信号与状态**：`signals.py`（28 信号目录 + 可靠性分级）；`state.py`（8 通道多尺度 3-D 观测 + 掩码标量，缺失物理不冒充零）。
- **动作与奖励**：`actions.py`（global/meso/local 分层 + 约束投影 + 原始/投影动作/hash/修复量 + 108/36/8 基线保留；全局动作粗格执行 + 升采样）；`reward.py`（可行性优先 + 拉格朗日温度乘子只增不减 + 性能门控 + 正式 reward None 语义）。
- **网络与策略**：`networks.py`（3-D CNN 编码器 + 9 辅助头 + 掩码损失 + 梯度冲突监控；torch 缺失 BLOCKED_NO_TORCH + numpy 接口探针全部通过）；`policy.py`（约束层级 SAC，连续复合动作与 SAC 兼容、`update_once` 单步接口、checkpoint；UNTRAINED）。
- **调度与课程**：`fidelity.py`（L0-L4 + 主动升级 + 高保真标签优先 + 失败不可被预测覆盖 + 代理偏差/排序一致性）；`curriculum.py`（课程 A-F；C/D/E 被物理闸门 BLOCKED；从 9s/9s2/9s3 真实历史构建 35 样本离线经验集，结构族隔离零泄漏）。
- **预算与基准**：`budget.py`（七口径计数，绝不等同官方 ≤500 迭代）；`baselines.py`（8 基准 + 7 消融 + 公平性审计）；`instability.py`（200/500 μm 官方起伏场景，真实单元研究，绝对通量掩码）。
- **环境与编排**：`env.py`（Gymnasium 三维 Env：每步真实分层动作 + 真实 L1 等温 PDE + naura.history/2 真实历史，候选几何 hash 唯一）；`trainer.py`（dry-run / 接口验证 / 用户启动闸门 + 监控面板只收真实事件）；`delivery.py`（交付报告：25 项需求矩阵 + 信号表 + 四问）。

CLI 新增 `orl-spec/check/dryrun/offline/eval/train/baseline/report/all`（命令总数 81）；PowerShell `-ORL`；测试 `tests/unit/test_official_rl.py` 35 项全部通过。

**关键实测**：`orl-all` 全链路约 9 s；8 步真实环境 episode 14.2 s（6 个真实几何变化步；best screen R 3.23e-4 Ω，SCREEN_ONLY；best_feasible=None）；真实历史三维动画 `runs/phase9v/history.mp4/.gif` 渲染自 `runs/official_rl/history.json`；numpy 接口探针：掩码零梯度、损失下降、有限差分零误差。

**四问结论**（详见 `reports/official_rl_delivery.md`）：(1) 接口层可真实训练（Env/动作/物理/历史全真实），但 torch 缺失且正式训练从未启动，当前无任何已训练策略；(2) 已验证可用信号 = 几何族 + SCREEN_ONLY 电学，100 V 温度/辐射/寿命全部掩码；(3) 切换完整官方目标需 100 V 电路澄清 + 出现可行候选类 + 辐射收敛验证 + 蒸发与寿命核准；(4) 公平比较框架就绪（共享预算账本 + 同一物理 hash），物理闸门打开前只能比较 SCREEN_ONLY 口径。

**本轮仍未启动任何正式 SAC 训练 / COMSOL / 大规模搜索。**

