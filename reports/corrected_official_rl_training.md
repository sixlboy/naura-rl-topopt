# 三维纯钨结构 · 真实 SAC 训练交付报告

- **运行**：`sac_physics_s0_2000`

> 状态：本文件是 2026-11-25 13:11 的**早期 v1 快照**，其中 B/C 结果属于课程/标签缺陷修正前的
> 作废分代；最终以 `reports/corrected_sac_delivery.md` 与 `reports/corrected_sac_analysis.json`
> 的 v2 判定为准。本文件保留不覆盖，仅用于追溯早期训练过程。
- **生成时间**：2026-11-25 13:11:43
- **计算设备**：cuda（NVIDIA GeForce RTX 5070 Ti，
  torch 2.11.0+cu128）
- **物理口径**：100 V DC、3000 °C 上限、材料物性、等体积整数约束 —— **全部未修改**

> `best_screen_R` 是 0.5 mm **SCREEN_ONLY** 等温电学量，不是官方性能指标。
> 官方 100 V 无稳态解时温度一律为 `null`；辐射/寿命 `UNVERIFIED` → 正式 reward 与官方评分均为 `None`。

---

## 1. 已训练的 SAC 模型权重

| 项 | 值 |
|---|---|
| 状态 | `TRAINED`（stop_reason `None`） |
| 权重文件 | `runs\official_rl_train\sac_physics_s0_2000\checkpoints\final.pt` |
| Checkpoint 目录 | `runs\official_rl_train\sac_physics_s0_2000\checkpoints` |
| Checkpoint 数 | 7 |
| 梯度更新 | 1953 次；权重确实改变 `True` |
| Replay Buffer | 2000 条真实转移 |

网络：3-D CNN 编码器（coarse 8×8×8×16 + medium 8×16×16×32）+ 9 辅助头；
SAC 双 critic + target polyak + 重参数化 actor + 自动熵温。

## 2. 实际训练步数、学习曲线与 Checkpoint

- 实际执行 **2000** 步（计划 2000），四阶段课程按进度比例分配。
- 学习曲线：`learning_curves.png`（reward、最佳 SCREEN_ONLY R、合法动作比、actor/critic loss、alpha、300 W 诊断 T_max）。
- Checkpoint 每 250 步落盘，支持 `resume=True` 断点续训；续训时审计计数（去重几何、100 V 复评记录、求解耗时）一并恢复。
- 物理求解成本：100 V 耦合 21 次 / 37.97 s；
  300 W 诊断 50 次 / 110.027 s；
  每步 1 次 L1 等温电学筛选。

## 3. 最佳三维结构

| 项 | 值 |
|---|---|
| 设计格数 / 官方格数 | 296400 / 296400（等体积 `True`） |
| 体积（栅格 / 解析） | 296.4 / 294.5 mm³ |
| STL | `runs\official_rl_train\corrected_delivery\best_structure.stl`（285384 三角面，14269284 B） |
| STL 签名体积 | 296.4 mm³（与格数体积一致） |
| STL 水密 / 流形 | `False` / `False` |
| 曲面闭合 / 边界边 / 非流形边 | `True` / 0 / 1638 |

> 边界边为 0 → 曲面**闭合**，签名体积按散度定理精确；
> 非流形边 1638 来自**仅棱接触**的相邻体素（6-连通合法，但均匀体素表面在
> 棱接触处由 4 个面共享一条边），属几何事实而非导出缺陷；因此 STL 可直接切片打印，
> 但不能直接作为 B-rep 实体。
> **STEP 未提供**：无 B-rep 内核，按规则 58 不写"已导出 STEP"。

## 4. 真实物理性能与可信度

| 工况 | status | R [Ω] | P [W] | T_max [K] | T_std [K] | P(0–3 µm) [W] |
|---|---|---|---|---|---|---|
| OFFICIAL 100 V DC | `OVER_TEMPERATURE` | 0.004468 | 2.238e+06 | — | — | — |
| DIAGNOSTIC 300 W | `OK` | — | 300 | 2,241 | 56.52 | 264.2 |

**可信度分级**

| 量 | 等级 | 依据 |
|---|---|---|
| L0 几何（等体积/连通/电极/尺度） | **VERIFIED** | 0.1 mm 设计格整数判据 + BFS |
| L1 等温电学 R/P | **SCREEN_ONLY** | 0.5 mm 真实 PDE，粗化守卫 `RANKABLE` |
| 官方 100 V 耦合 | **REAL / 结论为不可行** | 真实电-热-辐射耦合；`OVER_TEMPERATURE` → T=`null` |
| 300 W 诊断温度 | **DIAGNOSTIC_NOT_OFFICIAL** | 真实稳态场，但功率是输入 |
| 0–3 µm 净辐射 | **UNVERIFIED** | `BLOCKED_RADIATION_GEOMETRY`（面积相位敏感 11.3%） |
| 寿命 | **UNVERIFIED** | `EVAP_SIGN_UNRESOLVED` + `LIFETIME_DEFINITION_AMBIGUOUS` |

## 5. 公平对照（等步数预算 2000）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| `sac_pbrs_s0_2000` | sac_pbrs | 0 | 2000 | 0.004559 | 0.728 | 1953 | 2000 | 21 | 0 | 1,614 |
| `sac_pbrs_s1_2000` | sac_pbrs | 1 | 2000 | 0.006426 | 0.7635 | 1953 | 2000 | 21 | 0 | 1,490 |
| `sac_pbrs_s2_2000` | sac_pbrs | 2 | 2000 | 0.00386 | 0.796 | 1953 | 2000 | 21 | 0 | 1,560 |
| `sac_physics_s0_2000` | sac_physics | 0 | 2000 | 0.00447 | 0.7185 | 1953 | 2000 | 21 | 0 | 1,539 |
| `sac_physics_s1_2000` | sac_physics | 1 | 2000 | 0.006943 | 0.675 | 1953 | 2000 | 21 | 0 | 1,476 |
| `sac_physics_s2_2000` | sac_physics | 2 | 2000 | 0.005905 | 0.6225 | 1953 | 2000 | 21 | 0 | 1,464 |

- 同一 12 维分层动作空间、同一 L1 物理评价器、同一课程比例、同一预算。
- `random` = 均匀随机连续动作；`global_search` = 既有三维全局搜索（每步提 3 个候选，
  用**真实粗格电学 PDE** 择优；这些候选解已计入 `PDE 调用`，因此它的物理成本高于单候选方法，
  必须按 PDE 预算另读）；`sac_standard` = 仅几何+电学、无热学阶段与辅助头；
  `sac_full` = 完整多物理反馈 + 辅助头。
- **多种子**：见 `comparison.json` 的 `equal_budget` 中 0 个 `sac_full` 种子
  （中位数 — Ω）；**不报告"最好的一次"**。
- best_screen_R is a SCREEN_ONLY coarse-lattice quantity, not an official performance metric. No official score is produced while radiation / lifetime are UNVERIFIED and no 100 V candidate converges below the 3000 degC limit.

**本轮对照的读法**

最终数据驱动判定已生成，见 `reports/corrected_sac_delivery.md` 第 2–3 节与
`reports/corrected_sac_analysis.json`：v2 的 3 种子等预算分布显示，Q1 实验支持
（Model B 的合法动作率与去重几何数同时高于 Model A）、Q2 不支持（修正后 SAC
未稳定超过随机基线）、Q3 不支持（100 V 确认超温率 100%，可行结构 0）、Q4 否。
下表 v1 结果保留作历史，不进入判定。

### 扩展预算运行（不与等预算表混比）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| （无扩展预算运行） | | | | | | | | | | |

> 课程按**进度比例**映射四阶段，因此长运行的"前 2000 步"并不等于一个 2000 步运行的课程暴露；
> 等预算表只收录 `steps_planned == 2000` 的运行。

## 6. 三维 SAC 演化动画

- 状态：`OK`，帧数 67，标注 **ACTUAL SAC TRAINING HISTORY**
- MP4：`runs\official_rl_train\corrected_delivery\phase9v\history.mp4`
- GIF：`runs\official_rl_train\corrected_delivery\phase9v\history.gif`
- 帧来源：`runs\official_rl_train\sac_physics_s0_2000\history.json`
- 完整历史：`runs\official_rl_train\sac_physics_s0_2000\history.json`
- 抽样：1 in 20 geometry-changing REAL steps; omitted steps are NOT interpolated and stay in telemetry.jsonl；**零插值**，被省略的步仍在 `telemetry.jsonl`。
- 渲染子集：存 67 帧 →
  渲染 67 帧
  （all stored real frames），仍是真实帧、**零插值**。
- **接受数有两种口径，不可互相引用**：动画里 `accepted_flag=True` 的帧共
  8 个（受抽样影响，不是改进次数）；
  优化器全运行的真实设计改进次数为 198
  （全运行共 2000 个环境步）。
  逐帧明细见 `phase9v/history_manifest.json` 的 `n_accepted_frames` /
  `n_design_improvements` / `history_sampling`。

## 7. 训练中发现的问题与已验证的修正

1. **`n_distinct_geometry_candidates` 恒为 0**（计数从未累加）→ 改为按真实 `geometry_hash` 去重计数；
   本轮该字段为 1437。单测 `test_train_runner.py` 覆盖。
2. **`official_feasible_structures` 硬编码 0 且理由伪造**（烟测从未跑过任何 100 V 求解）→
   改为每 100 步与末步执行**真实 100 V 耦合求解**，
   结果写入 `official_100v_evaluations`；本轮真实复评 21 次，
   判定：21 REAL 100 V coupled solves on accepted designs: OVER_TEMPERATURE=21; feasible=0. A result below the official 3000 C limit additionally requires an equal-volume design lattice, single connectivity and a rankable coarse guard. Radiation/lifetime remain UNVERIFIED, so formal reward stays None (AGENTS #55/#68/#87)
3. **动画历史每步存 960 KB 掩码 → 单次训练数 GB** → 增加 `history_stride` 抽样（真实步、零插值），
   并在 manifest/页面显式写明；完整逐步记录仍在 telemetry。
4. **`env.save_history` 的 provenance 恒为"no SAC training run"** → 改为由 runner 注入真实来源，
   避免把训练历史标成"未训练"。
5. **`geodesic_distance` 纯 Python BFS 是每步主要瓶颈（≈0.38 s/次）** → 改用等价的 scipy 稀疏图
   无权最短路，**逐位相同**，整步提速约 2.2×（1.12 → 0.52 s/步）；新增 `test_geodesic_speedup.py` 7 项精确性回归。
6. **课程按绝对步数分配**（不同预算的方法无法公平对比）→ 增加 `curriculum_mode="fractional"`，
   按进度比例映射四阶段。
7. **动画 manifest 的 `n_accepted` 与训练侧 `n_accepted` 被混为一谈**（前者受抽样影响）→
   拆成 `n_accepted_frames` / `n_design_improvements` / `n_steps_total`，并写明两者不可互引。
8. **帧内小图的 x 轴用的是列表下标而非真实 env step**，且单点前缀画不出线段；
   `R`（1e-3 量级）与累计成本（1e4 量级）同轴导致曲线贴地 → x 改真实 step、固定全运行范围、
   单点画 marker、只画 `R` 且用对数纵轴（成本仍在指标行与 CSV）。
9. **STL 审计把"非流形"与"不闭合"合并成 `watertight`** → 改为分别报告
   `closed_surface` / `edges_shared_by_1` / `edges_shared_by_more_than_2`：
   本轮最佳结构**闭合**（边界边 0）、非流形边
   1638（仅棱接触），体积可用、B-rep 不可用。

## 8. 是否找到满足全部官方约束的结构

**没有。** 本轮真实 100 V 复评 21 次，官方可行结构
**0** 个。根因是物理而非优化：实心坯料 100 V 焦耳功率
`2.46e8 W`，而 3273 K 辐射容量仅 `509.2 W`，差 `2.85e4` 倍；需要约 `19.6 Ω` 的电阻，
而本轮训练能达到的最佳 SCREEN_ONLY 电阻只有 `0.00447 Ω`，
即比理论目标 `3.774 Ω` 仍低约 `844.4` 倍。
即使理论上构造 0.5 mm 截面、1.178 m 路径的设计点（`R≈3.774 Ω`），100 V 仍对应 2650 W，
远超辐射散热能力。**结论：在给定 5×15 mm、100 V、等体积、3000 °C 的官方条件下，
"纯钨实心坯料改形貌"这一设计空间内不存在可行解**；这需要向官方澄清 100 V 的电路条件。

## 9. 尚未解决的物理模型问题

1. **100 V 与 5×15 mm 实心钨棒不自洽**（功率差 2.85e4 倍）：需官方澄清是否有串联电阻/限流/接触电阻。
2. **蒸发公式符号冲突**：官方印 `B=−1.023e5 K`，只有 `+1.023e5 K` 能复现官方图 1；`EVAP_SIGN_UNRESOLVED`。
3. **寿命定义不明确**：`L_i` 未定义 → `LIFETIME_DEFINITION_AMBIGUOUS`（650–1171 h 区间）。
4. **0–3 µm 辐射几何**：面积估计器相位极差 11.3 % → `BLOCKED_RADIATION_GEOMETRY`，不能进入奖励。
5. **0.1 mm 全坯 PDE 直接 LU >300 s** → 设计格只做几何，物理在 0.5 mm 粗格（`BLOCKED_COST` 如实标注）。
6. **粗格温度排序在 0.2 mm 翻转** → 0.5 mm 只能做数量级筛选，不能作温度排序或奖励。

---

## 数据完整性

- 官方电压 / 温度上限 / 材料物性 / 等体积约束：**均未修改**。
- 正式 reward：`None`；官方评分：**未产出**。
- 无稳态解不写温度；300 W 诊断温度从不冒充官方温度。
- 所有动画帧来自真实训练历史，零插值。
