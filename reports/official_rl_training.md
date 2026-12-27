# 三维纯钨结构 · 真实 SAC 训练交付报告

- **运行**：`sac_full_s0_20000_resume`
- **生成时间**：2026-11-25 09:49:39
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
| 权重文件 | `runs\official_rl_train\sac_full_s0_20000_resume\checkpoints\final.pt` |
| Checkpoint 目录 | `runs\official_rl_train\sac_full_s0_20000_resume\checkpoints` |
| Checkpoint 数 | 79 |
| 梯度更新 | 19907 次；权重确实改变 `True` |
| Replay Buffer | 14250 条真实转移 |

网络：3-D CNN 编码器（coarse 8×8×8×16 + medium 8×16×16×32）+ 9 辅助头；
SAC 双 critic + target polyak + 重参数化 actor + 自动熵温。

## 2. 实际训练步数、学习曲线与 Checkpoint

- 实际执行 **20002** 步（计划 20000），四阶段课程按进度比例分配。
- 学习曲线：`learning_curves.png`（reward、最佳 SCREEN_ONLY R、合法动作比、actor/critic loss、alpha、300 W 诊断 T_max）。
- Checkpoint 每 250 步落盘，支持 `resume=True` 断点续训；续训时审计计数（去重几何、100 V 复评记录、求解耗时）一并恢复。
- 物理求解成本：100 V 耦合 201 次 / 356.906 s；
  300 W 诊断 850 次 / 1543.109 s；
  每步 1 次 L1 等温电学筛选。

## 3. 最佳三维结构

| 项 | 值 |
|---|---|
| 设计格数 / 官方格数 | 296400 / 296400（等体积 `True`） |
| 体积（栅格 / 解析） | 296.4 / 294.5 mm³ |
| STL | `.\runs\official_rl_train\delivery\best_structure.stl`（253664 三角面，12683284 B） |
| STL 签名体积 | 296.4 mm³（与格数体积一致） |
| STL 水密 / 流形 | `False` / `False` |
| 曲面闭合 / 边界边 / 非流形边 | `True` / 0 / 1293 |

> 边界边为 0 → 曲面**闭合**，签名体积按散度定理精确；
> 非流形边 1293 来自**仅棱接触**的相邻体素（6-连通合法，但均匀体素表面在
> 棱接触处由 4 个面共享一条边），属几何事实而非导出缺陷；因此 STL 可直接切片打印，
> 但不能直接作为 B-rep 实体。
> **STEP 未提供**：无 B-rep 内核，按规则 58 不写"已导出 STEP"。

## 4. 真实物理性能与可信度

| 工况 | status | R [Ω] | P [W] | T_max [K] | T_std [K] | P(0–3 µm) [W] |
|---|---|---|---|---|---|---|
| OFFICIAL 100 V DC | `OVER_TEMPERATURE` | 0.008027 | 1.246e+06 | — | — | — |
| DIAGNOSTIC 300 W | `OK` | — | 300 | 2,403 | 140.5 | 266.6 |

**可信度分级**

| 量 | 等级 | 依据 |
|---|---|---|
| L0 几何（等体积/连通/电极/尺度） | **VERIFIED** | 0.1 mm 设计格整数判据 + BFS |
| L1 等温电学 R/P | **SCREEN_ONLY** | 0.5 mm 真实 PDE，粗化守卫 `RANKABLE` |
| 官方 100 V 耦合 | **REAL / 结论为不可行** | 真实电-热-辐射耦合；`OVER_TEMPERATURE` → T=`null` |
| 300 W 诊断温度 | **DIAGNOSTIC_NOT_OFFICIAL** | 真实稳态场，但功率是输入 |
| 0–3 µm 净辐射 | **UNVERIFIED** | `BLOCKED_RADIATION_GEOMETRY`（面积相位敏感 11.3%） |
| 寿命 | **UNVERIFIED** | `EVAP_SIGN_UNRESOLVED` + `LIFETIME_DEFINITION_AMBIGUOUS` |

## 5. 公平对照（等步数预算 20000）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| `random_s0_20000` | random | 0 | 20000 | 0.009402 | 0.4935 | 0 | 20000 | 201 | 0 | 13,556 |
| `sac_full_s0_20000_resume` | sac_full | 0 | 20002 | 0.008038 | 0.9534 | 19907 | 20000 | 201 | 0 | 9,631 |

- 同一 12 维分层动作空间、同一 L1 物理评价器、同一课程比例、同一预算。
- `random` = 均匀随机连续动作；`global_search` = 既有三维全局搜索（每步提 3 个候选，
  用**真实粗格电学 PDE** 择优；这些候选解已计入 `PDE 调用`，因此它的物理成本高于单候选方法，
  必须按 PDE 预算另读）；`sac_standard` = 仅几何+电学、无热学阶段与辅助头；
  `sac_full` = 完整多物理反馈 + 辅助头。
- **多种子**：见 `comparison.json` 的 `equal_budget` 中 1 个 `sac_full` 种子
  （中位数 0.008038 Ω）；**不报告"最好的一次"**。
- best_screen_R is a SCREEN_ONLY coarse-lattice quantity, not an official performance metric. No official score is produced while radiation / lifetime are UNVERIFIED and no 100 V candidate converges below the 3000 degC limit.

**本轮对照的读法（自动由实测数字生成）**

1. `sac_full` 同预算种子 1 个：0.008038 Ω，中位数 **0.008038 Ω**，极差 1.00×。
2. `random` 基线 **0.009402 Ω**；中位数之比 SAC / random = **0.85×**。
3. → 同预算下 SAC **低于**随机基线。这是本轮的负结果，不掩饰、不作有利截取。
4. 扩展预算运行 `sac_full_s0_6000`（6000 步）达到 **0.007577 Ω**。
5. 同 6000 步预算的 `random` 基线 **0.006753 Ω**；比值 **1.12×**（>1 表示 SAC 更好）。→ 长预算下 SAC 高出 12.2%，但仍是单种子、单预算点。
6. **按 PDE 预算归一**（步数不是共同货币：每步 1 次 L1 筛选 PDE，全局搜索另有候选筛选 PDE，`sac_full` 用 20000 次）：
7. `random_s0_20000`（`random`，20000 次 PDE，成本为 SAC 的 1.00×）→ 0.009402 Ω；SAC / 基线 = **0.855×**（-14.5%）。这是**相同 PDE 预算**的对照。

### 扩展预算运行（不与等预算表混比）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| `global_search_s0_2000` | global_search | 0 | 2000 | 0.007484 | 0.8895 | 0 | 6616 | 21 | 0 | 3,489 |
| `random_s0_2000` | random | 0 | 2000 | 0.00566 | 0.5645 | 0 | 2000 | 21 | 0 | 1,451 |
| `random_s0_6000` | random | 0 | 6000 | 0.006753 | 0.5155 | 0 | 6000 | 61 | 0 | 4,104 |
| `sac_full_s0_2000` | sac_full | 0 | 2000 | 0.004094 | 0.7705 | 1953 | 2000 | 21 | 0 | 1,594 |
| `sac_full_s0_6000` | sac_full | 0 | 6000 | 0.007577 | 0.8635 | 5953 | 6000 | 61 | 0 | 4,092 |
| `sac_full_s1_2000` | sac_full | 1 | 2000 | 0.005706 | 0.62 | 1953 | 2000 | 21 | 0 | 1,565 |
| `sac_full_s2_2000` | sac_full | 2 | 2000 | 0.006776 | 0.705 | 1953 | 2000 | 21 | 0 | 1,559 |
| `sac_standard_s0_2000` | sac_standard | 0 | 2000 | 0.005085 | 0.842 | 1953 | 2000 | 21 | 0 | 1,533 |

> 课程按**进度比例**映射四阶段，因此长运行的"前 2000 步"并不等于一个 2000 步运行的课程暴露；
> 等预算表只收录 `steps_planned == 20000` 的运行。

## 6. 三维 SAC 演化动画

- 状态：`OK`，帧数 118，标注 **ACTUAL SAC TRAINING HISTORY**
- MP4：`.\runs\official_rl_train\delivery\phase9v\history.mp4`
- GIF：`.\runs\official_rl_train\delivery\phase9v\history.gif`
- 帧来源：`runs\official_rl_train\sac_full_s0_20000_resume\history_render.json`
- 完整历史：`runs\official_rl_train\sac_full_s0_20000_resume\history.json`
- 抽样：1 in 40 geometry-changing REAL steps; omitted steps are NOT interpolated and stay in telemetry.jsonl；**零插值**，被省略的步仍在 `telemetry.jsonl`。
- 渲染子集：存 352 帧 →
  渲染 118 帧
  （每 3 个已存真实帧取 1 个（含末帧）），仍是真实帧、**零插值**。
- **接受数有两种口径，不可互相引用**：动画里 `accepted_flag=True` 的帧共
  0 个（受抽样影响，不是改进次数）；
  优化器全运行的真实设计改进次数为 35
  （全运行共 20000 个环境步）。
  逐帧明细见 `phase9v/history_manifest.json` 的 `n_accepted_frames` /
  `n_design_improvements` / `history_sampling`。

## 7. 训练中发现的问题与已验证的修正

1. **`n_distinct_geometry_candidates` 恒为 0**（计数从未累加）→ 改为按真实 `geometry_hash` 去重计数；
   本轮该字段为 19069。单测 `test_train_runner.py` 覆盖。
2. **`official_feasible_structures` 硬编码 0 且理由伪造**（烟测从未跑过任何 100 V 求解）→
   改为每 100 步与末步执行**真实 100 V 耦合求解**，
   结果写入 `official_100v_evaluations`；本轮真实复评 201 次，
   判定：201 REAL 100 V coupled solves on accepted designs: OVER_TEMPERATURE=201; feasible=0. A result below the official 3000 C limit additionally requires an equal-volume design lattice, single connectivity and a rankable coarse guard. Radiation/lifetime remain UNVERIFIED, so formal reward stays None (AGENTS #55/#68/#87)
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
   1293（仅棱接触），体积可用、B-rep 不可用。

## 8. 是否找到满足全部官方约束的结构

**没有。** 本轮真实 100 V 复评 201 次，官方可行结构
**0** 个。根因是物理而非优化：实心坯料 100 V 焦耳功率
`2.46e8 W`，而 3273 K 辐射容量仅 `509.2 W`，差 `2.85e4` 倍；需要约 `19.6 Ω` 的电阻，
而本轮训练能达到的最佳 SCREEN_ONLY 电阻只有 `0.008038 Ω`，
即比理论目标 `3.774 Ω` 仍低约 `469.5` 倍。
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
