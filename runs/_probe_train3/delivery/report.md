# 三维纯钨结构 · 真实 SAC 训练交付报告

- **运行**：`smoke_sac_full`
- **生成时间**：2026-11-24 08:38:25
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
| 权重文件 | `runs\_probe_train3\official_rl_train\smoke_sac_full\checkpoints\final.pt` |
| Checkpoint 目录 | `runs\_probe_train3\official_rl_train\smoke_sac_full\checkpoints` |
| Checkpoint 数 | 2 |
| 梯度更新 | 21 次；权重确实改变 `True` |
| Replay Buffer | 24 条真实转移 |

网络：3-D CNN 编码器（coarse 8×8×8×16 + medium 8×16×16×32）+ 9 辅助头；
SAC 双 critic + target polyak + 重参数化 actor + 自动熵温。

## 2. 实际训练步数、学习曲线与 Checkpoint

- 实际执行 **24** 步（计划 24），四阶段课程按进度比例分配。
- 学习曲线：`learning_curves.png`（reward、最佳 SCREEN_ONLY R、合法动作比、actor/critic loss、alpha、300 W 诊断 T_max）。
- Checkpoint 每 8 步落盘，支持 `resume=True` 断点续训；续训时审计计数（去重几何、100 V 复评记录、求解耗时）一并恢复。
- 物理求解成本：100 V 耦合 3 次 / 2.365 s；
  300 W 诊断 3 次 / 2.048 s；
  每步 1 次 L1 等温电学筛选。

## 3. 最佳三维结构

| 项 | 值 |
|---|---|
| 设计格数 / 官方格数 | 296400 / 296400（等体积 `True`） || 体积（栅格 / 解析） | 296.4 / 294.5 mm³ |
| STL | `runs\_probe_train3\delivery\best_structure.stl`（108684 三角面，5434284 B） |
| STL 签名体积 | 296.4 mm³（与格数体积一致） |
| STL 水密 / 非流形边 | `False` / 95 |

> 非流形边来自**仅棱接触**的体素对（6-连通合法，但均匀体素表面在棱接触处天然非流形），
> 不是导出缺陷；签名体积与 `n_cells·h³` 一致说明曲面仍闭合。
> **STEP 未提供**：无 B-rep 内核，按规则 58 不写"已导出 STEP"。

## 4. 真实物理性能与可信度

| 工况 | status | R [Ω] | P [W] | T_max [K] | T_std [K] | P(0–3 µm) [W] |
|---|---|---|---|---|---|---|
| OFFICIAL 100 V DC | `OVER_TEMPERATURE` | 2.419e-04 | 4.133e+07 | — | — | — |
| DIAGNOSTIC 300 W | `OK` | — | 300 | 2744 | 48.59 | 279.3 |

**可信度分级**

| 量 | 等级 | 依据 |
|---|---|---|
| L0 几何（等体积/连通/电极/尺度） | **VERIFIED** | 0.1 mm 设计格整数判据 + BFS |
| L1 等温电学 R/P | **SCREEN_ONLY** | 0.5 mm 真实 PDE，粗化守卫 `RANKABLE` |
| 官方 100 V 耦合 | **REAL / 结论为不可行** | 真实电-热-辐射耦合；`OVER_TEMPERATURE` → T=`null` |
| 300 W 诊断温度 | **DIAGNOSTIC_NOT_OFFICIAL** | 真实稳态场，但功率是输入 |
| 0–3 µm 净辐射 | **UNVERIFIED** | `BLOCKED_RADIATION_GEOMETRY`（面积相位敏感 11.3%） |
| 寿命 | **UNVERIFIED** | `EVAP_SIGN_UNRESOLVED` + `LIFETIME_DEFINITION_AMBIGUOUS` |

## 5. 公平对照（等步数预算 24）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| `smoke_sac_full` | sac_full | 0 | 24 | 2.421e-04 | 0.6667 | 21 | 24 | 3 | 0 | 2e+01 |
| `smoke_random` | random | 0 | 24 | 0.001609 | 0.7083 | 0 | 24 | 3 | 0 | 2e+01 |
| `smoke_global` | global_search | 0 | 24 | 4.721e-04 | 0.9583 | 0 | 24 | 3 | 0 | 4e+01 |
| `smoke_sac_standard` | sac_standard | 0 | 24 | 2.421e-04 | 0.6667 | 21 | 24 | 3 | 0 | 2e+01 |

- 同一 12 维分层动作空间、同一 L1 物理评价器、同一课程比例、同一预算。
- `random` = 均匀随机连续动作；`global_search` = 既有三维全局搜索（每步 3 个候选 + 贪心筛选，
  因此 PDE 调用更高，需按 PDE 预算另读）；`sac_standard` = 仅几何+电学、无热学阶段与辅助头；
  `sac_full` = 完整多物理反馈 + 辅助头。
- **多种子**：见 `comparison.json` 的 `equal_budget` 中 3 个 `sac_full` 种子；不报告"最好的一次"。
- best_screen_R is a SCREEN_ONLY coarse-lattice quantity, not an official performance metric. No official score is produced while radiation / lifetime are UNVERIFIED and no 100 V candidate converges below the 3000 degC limit.

### 扩展预算运行（不与等预算表混比）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| （无扩展预算运行） | | | | | | | | | | |

> 课程按**进度比例**映射四阶段，因此长运行的"前 2000 步"并不等于一个 2000 步运行的课程暴露；
> 等预算表只收录 `steps_planned == 24` 的运行。

## 6. 三维 SAC 演化动画

- 状态：`OK`，帧数 3，标注 **—**
- MP4：`runs\_probe_train3\delivery\phase9v\history.mp4`
- GIF：`runs\_probe_train3\delivery\phase9v\history.gif`
- 帧来源：`runs\_probe_train3\official_rl_train\smoke_sac_full\history_render.json`
- 完整历史：`runs\_probe_train3\official_rl_train\smoke_sac_full\history.json`
- 抽样：1 in 4 geometry-changing REAL steps; omitted steps are NOT interpolated and stay in telemetry.jsonl；**零插值**，被省略的步仍在 `telemetry.jsonl`。
- 渲染子集：存 5 帧 →
  渲染 3 帧
  （every 2th stored real frame (+ last)），仍是真实帧、**零插值**。

## 7. 训练中发现的问题与已验证的修正

1. **`n_distinct_geometry_candidates` 恒为 0**（计数从未累加）→ 改为按真实 `geometry_hash` 去重计数；
   本轮该字段为 16。单测 `test_train_runner.py` 覆盖。
2. **`official_feasible_structures` 硬编码 0 且理由伪造**（烟测从未跑过任何 100 V 求解）→
   改为每 12 步与末步执行**真实 100 V 耦合求解**，
   结果写入 `official_100v_evaluations`；本轮真实复评 3 次，
   判定：3 REAL 100 V coupled solves on accepted designs: OVER_TEMPERATURE=3; feasible=0. A result below the official 3000 C limit additionally requires an equal-volume design lattice, single connectivity and a rankable coarse guard. Radiation/lifetime remain UNVERIFIED, so formal reward stays None (AGENTS #55/#68/#87)
3. **动画历史每步存 960 KB 掩码 → 单次训练数 GB** → 增加 `history_stride` 抽样（真实步、零插值），
   并在 manifest/页面显式写明；完整逐步记录仍在 telemetry。
4. **`env.save_history` 的 provenance 恒为"no SAC training run"** → 改为由 runner 注入真实来源，
   避免把训练历史标成"未训练"。
5. **`geodesic_distance` 纯 Python BFS 是每步主要瓶颈（≈0.38 s/次）** → 改用等价的 scipy 稀疏图
   无权最短路，**逐位相同**，整步提速约 2.2×（1.12 → 0.52 s/步）；新增 `test_geodesic_speedup.py` 7 项精确性回归。
6. **课程按绝对步数分配**（不同预算的方法无法公平对比）→ 增加 `curriculum_mode="fractional"`，
   按进度比例映射四阶段。

## 8. 是否找到满足全部官方约束的结构

**没有。** 本轮真实 100 V 复评 3 次，官方可行结构
**0** 个。根因是物理而非优化：实心坯料 100 V 焦耳功率
`2.46e8 W`，而 3273 K 辐射容量仅 `509.2 W`，差 `2.85e4` 倍；需要约 `19.6 Ω` 的电阻，
而本轮训练能达到的最佳 SCREEN_ONLY 电阻只有 `2.421e-04 Ω`，
即比理论目标 `3.774 Ω` 仍低约 `1.559e+04` 倍。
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
