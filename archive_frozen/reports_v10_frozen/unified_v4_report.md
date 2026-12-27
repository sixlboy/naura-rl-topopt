# v4 物理可行候选驱动的强化学习优化 — 统一交付报告

项目：`.`。本轮不新增 RL 算法模块；B2 的 SAC 保持不变，改变的是**起点**与**已验证可行解的排序依据**。

## 0. 核心问题的直接回答

**已存在一个数值温度合格的串联结构，强化学习能否在保持真实物理约束的条件下，进一步改善它的有效辐射性能，并发现更优的不同拓扑？**

- **不同拓扑确实存在更好的候选**：`branch_stubs` 在同样满足 100 V 温度约束（T_max=1736.0 K < 3273.15 K）的前提下，真实 0-3 μm 净出射 221.49 W，比 S1 的 204.23 W 高 8.45%（超过 2% 排序阈值）。
- 它的电阻 33.79 Ω、输入功率 296.0 W，温度裕量 1537.2 K。
- 但这是**结构化物理扰动**发现的，不是 RL 独立搜索得到的；RL 部分见第 5 节。
- 全部结论仍受 `D8 盒包络` 与 `端点接触面积` 两个未验证假设约束；不能升级为官方可行。

- **RL 部分的答案是负的**：15 次运行 × 每次 7 次真实 100 V 复评中，step>0 之后出现的可行解共 **0** 个。所有可行结构都在 step 0 就存在（即起点本身），无先验的圆柱/随机/局部三臂 600 步内一次都没有温度合格。
- 带先验臂的 best band1 与各自起点的 band1 差值全部为 **0.00 W**：RL 没有提高有效辐射。上面的 +8.45% 是结构化物理扰动的结果，不能记到 RL 账上。
- 这不等于「RL 无效」的普遍结论，只说明在本轮 600 步预算、0.2 mm 求解格与硬约束投影下，SAC 没能在 S1 附近找到新的可行结构；带先验起点与先验获取成本见第 5 节。

## 1. S1 三维物理复核

结论：**PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS**；官方可行声明：**否**；失败项：无。

| 复核项 | 关键实测 | 分级 |
|---|---|---|
| 几何与体积 | {"hash_recomputed": "6da96cdebb6f3aa4910f", "hash_stored": "6da96cdebb6f3aa4910f", "hash_match": true, "shape": [80, 80, 150], "mesh_m": 0.0001, "mesh_mm": 0.1} | NUMERICALLY_SOLVED |
| 0.2 mm 粗化守护 | {"k": 2, "coarse_pitch_mm": 0.2, "coarse_shape": [40, 40, 75], "coarse_cells": 37249, "phantom_edges": 0, "topology_preserved": true} | NUMERICALLY_SOLVED |
| 100 V 耦合稳态 | {"radiation_model": {"n_rays": 4, "far_field_cells": 4, "n_facets": 124634, "sparse_nnz": 315424, "row_sum_error": 0.757302157881182, "build_seconds": 38.33803950017318}, "run_n5_tol1": {... | NUMERICALLY_SOLVED |
| 电学功率守恒 | {"I_A": 2.8105321183657335, "R_Ohm": 35.580450885630846, "P_W": 281.0532117938817, "voltage_V": 100.0, "i_in_A": 2.810532119516179, "i_out_A": 2.8105321172152875} | NUMERICALLY_SOLVED |
| 真实最高温 | {"T_max_full_grid_K": 1654.709548070526, "T_max_material_mask_K": 1654.709548070526, "T_min_full_grid_K": 300.0, "T_min_material_K": 1455.2784057910962, "T_mean_material_K": 1480.71736457... | NUMERICALLY_SOLVED |
| 电极接触 | {"design_grid": {"contact_cells_bottom_top": [5, 5], "electrode_blobs_3x3_bottom_top": {"bottom": 1, "top": 1}, "n_components": 1, "n_floating_cells": 0, "single_contact_each_face": true}... | NUMERICALLY_SOLVED |
| 包络与投影 | {"D8_cylinder": {"radius_m": 0.004, "cells_outside_D8": 74556, "volume_outside_D8_m3": 7.455600000000001e-08, "fraction_of_material_outside_D8": 0.25153846153846154}, "box_envelope": {"ha... | NUMERICALLY_SOLVED |
| 表面积与辐射面元 | {"design_0p1mm": {"exposed_facets": 498552, "area_subcell_m2": 0.003657449036836624, "area_raw_m2": 0.00498552, "cell_face_area_m2": 1e-08}, "coarse_0p2mm": {"exposed_facets": 124638, "ar... | NUMERICALLY_SOLVED |
| 稳态收敛 | {"outer_settings": {"v3_like": {"n_outer": 5, "tol_K": 1.0, "used_iterations": 5, "T_max_K": 1658.5278123773912}, "tight": {"n_outer": 12, "tol_K": 0.2, "used_iterations": 9, "T_max_K": 1... | NUMERICALLY_SOLVED |
| 瞬态电学重算 | {"source_model_from_v3": "FIXED_Q_FROM_100V_COUPLED_STEADY_NOT_RECOUPLED_EACH_STEP", "source_code_evidence": "80:         # Fixed Joule source taken from the converged 100 V coupled field... | THEORETICAL |
| 电极导热 | {"upper_bound_W": 10455.4, "upper_bound_source": "reports/phase9_radiation_objective_audit.md:35", "verbatim_line": "**电极导热是一个被忽略的大通道。** 若电极块被当成热沉（300 K）、接触长度 1 mm，取该温度下钨的导热系数（约 100 W/(m·... | UNVERIFIED |

**复核发现的两个必须披露的修正：**

- v3 的外层耦合用尽 5 次迭代（未完全收敛，最后一次 dT=20.61 K）。把外层放宽到 12 次/0.2 K 后 9 次收敛，T_max 从 1658.53 K 变为 1654.71 K（Δ=3.82 K），R 变化 0.375 Ω；本报告与 v4 一律采用收敛值。
- 整数体积投影补了 48648 格，其中 46208 格落在折返间隙，使冷态筛选电阻下降约 41%。这是**投影的几何副作用**，不是物理改善；粗化守护只检查粗格 phantom edge，检测不到设计格层面的加粗。
- 结构有 74556 个实体格（25.2%）落在 D8 圆柱之外。

## 2. S1 附近的电阻—温度—辐射响应面

真实 100 V 稀疏辐射耦合（n_rays=4, far_field=4, h=0.2 mm），外层迭代收敛判据 12 次/0.2 K；共 9 个候选，3 个完成求解。

| 候选 | R (Ω) | P (W) | T_max (K) | 裕量 (K) | band1 (W) | 遮挡 | 物理标记 |
|---|---:|---:|---:|---:|---:|---:|---|
| s1_base | 35.578 | 281.1 | 1654.7 | 1618.4 | 204.23 | 0.174 | — |
| pitch_0p6 | 0.020 | 490375.3 | — | — | 25294148960.08 | 0.060 | R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT, RADIATED_ABOVE_ELECTRICAL_INPUT |
| pitch_0p8 | 0.010 | 1048876.8 | — | — | 4060089024750.40 | 0.034 | R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT, RADIATED_ABOVE_ELECTRICAL_INPUT |
| wire_0p3_pitch_0p6 | 9.596 | 1042.1 | 3977.5 | -704.4 | 920.10 | 0.165 | ABOVE_TEMPERATURE_LIMIT |
| wire_0p3_pitch_0p8 | 0.012 | 866842.9 | — | — | 1561637949723.18 | 0.055 | R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT, RADIATED_ABOVE_ELECTRICAL_INPUT |
| wire_0p6_pitch_0p8 | — | — | — | — | — | — | — |
| local_thick_mid | — | — | — | — | — | — | — |
| local_thick_top | — | — | — | — | — | — | — |
| branch_stubs | 33.785 | 296.0 | 1736.0 | 1537.2 | 221.49 | 0.170 | — |

**响应关系（真实 PDE，非拟合）**：降低 R 会提高输入功率 P=U²/R，进而提高 T_max；当 R 降到约 10 Ω 时 T_max 已超过 3273.15 K。温度合格区大致在 R≈30–36 Ω，S1 与分支候选都在其中。`pitch_0p6/0p8/wire_0p3_p0p8` 出现 R<1 Ω 与辐射大于电输入，判定为投影诱发的并联短路，已显式标为不合格，不参与排名。

## 3. 可信可行候选清单与经验库

经验库：`data/feasible_library/`（index.json + 每候选 mask.npy/meta.json），当前 10 条记录。

| 候选 | 格数 | 整数体积 | 分级 | 库内状态 | R (Ω) | T_max (K) | band1 (W) |
|---|---:|---|---|---|---:|---:|---:|
| branch_stubs | 296400 | 是 | PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS | FEASIBLE_UNDER_ASSUMPTIONS | 33.785 | 1736.0 | 221.49 |
| local_thick_mid | 296400 | 是 | UNVERIFIED | NOT_SOLVED | — | — | — |
| local_thick_top | 296400 | 是 | UNVERIFIED | NOT_SOLVED | — | — | — |
| pitch_0p6 | 296400 | 是 | UNVERIFIED | REJECTED_SHORT_CIRCUIT | 0.020 | — | 25294148960.08 |
| pitch_0p8 | 296400 | 是 | UNVERIFIED | REJECTED_SHORT_CIRCUIT | 0.010 | — | 4060089024750.40 |
| s1_base | 296400 | 是 | PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS | FEASIBLE_UNDER_ASSUMPTIONS | 35.578 | 1654.7 | 204.23 |
| s1_series_box | 296400 | 是 | PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS | FEASIBLE_UNDER_ASSUMPTIONS | 35.578 | 1654.7 | 204.23 |
| wire_0p3_pitch_0p6 | 296400 | 是 | UNVERIFIED | REJECTED_OVER_TEMPERATURE | 9.596 | 3977.5 | 920.10 |
| wire_0p3_pitch_0p8 | 296400 | 是 | UNVERIFIED | REJECTED_SHORT_CIRCUIT | 0.012 | — | 1561637949723.18 |
| wire_0p6_pitch_0p8 | 296400 | 是 | UNVERIFIED | NOT_SOLVED | — | — | — |

- 同一几何 `6da96cdebb6f3aa4910f` 有多个记录（s1_base, s1_series_box）：它们描述同一个物理实体，证据强度已按最强记录统一；合并动作见 `reports/library_evidence_merge.json`，未新增任何求解。

只有 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS` 的候选可用于可行起点；该标签表示：在 D8 盒包络 + 端点接触假设下，真实 100 V 耦合解温度低于上限，但官方包络与接触面积未获核准。

## 4. 0-3 μm 有效辐射目标的可信度

判定：`usable_as_formal_objective = 是`，回答：**有条件允许**。

适用范围：仅作为同一物理模型、同一粗化规则下的相对排序量；禁止作为绝对官方性能数值或完整功率账。

强制条件：

- 辐射求解网格 h <= 0.2 mm（0.5 mm 上 subcell 面积相位伪影达 11.33 %）
- 只比较 > 2 % 的 P_net_band1_W 差异（0.2 mm 相位伪影 1.94 %）
- 稀疏 far_field_cells 的使用必须与已验证案例同规则；ff>=8 时与稠密一致，S1 使用的 ff=4 是已标注近似（小案例偏差约 0.04 %）
- 光谱分额数值积分相对误差 < 1e-4（无量纲积分实测 ~1e-15，直接 λ 积分交叉验证 ~1e-9）
- n_rays 与 far_field_cells 敏感性在 2 % / 1 % 阈值内
- 必须同时报告电极导热 NOT_MODELED 及上界；不得用 P_net_band1_W 代表 total power 或官方最终性能排名
- S1 几何本身为 UNVERIFIED 的折返路径 + 端点电极斑块，进入正式排名前需单独的几何合法性判定

硬失败项：['C4b']（C4b is an intentionally failed USAGE test, not a radiation-model failure: coarsening S1 to 0.5 mm destroys its folded topology. It forbids using h=0.5 mm for S1 ranking and is already covered by the h<=0.2 mm condition above.）

## 5. 修改后的 RL 训练与公平对照

预算 600 步/运行，3 随机种子/臂，同一动作空间、同一 0.2 mm 求解格、同一 L1 筛选、同一 100 V 复评周期。

| 臂 | 运行 | 有可行解 | 温度通过率 | 最佳 band1 (W) | 输入功率 (W) | T_max (K) | 首个可行 PDE | 去重几何 | 总 PDE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b2_cylinder | 3 | 0 | 0.000 | — ± 0.00 | — | — | — | 457.7 | 608.0 |
| b2_feasible | 3 | 3 | 0.143 | 204.18 ± 0.00 | 281.0 | 1654.6 | 2.0 | 420.0 | 608.0 |
| b2_mixed | 3 | 2 | 0.095 | 212.81 ± 8.62 | 288.4 | 1695.2 | 2.0 | 428.7 | 608.0 |
| random | 3 | 0 | 0.000 | — ± 0.00 | — | — | — | 267.7 | 608.0 |
| local | 3 | 0 | 0.000 | — ± 0.00 | — | — | — | 491.0 | 608.0 |

相对随机的保守判据（`arm_mean − arm_std > random_mean`，指标为 best band1）：

| 臂 | arm mean | arm std | random mean | 相对起点增益 | step>0 可行数 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| b2_cylinder | — | 0.00 | — | — | 0 | NO_FEASIBLE_IN_EITHER_ARM |
| b2_feasible | 204.18 | 0.00 | — | 0.00 | 0 | ARM_FEASIBLE_RANDOM_NONE |
| b2_mixed | 212.81 | 8.62 | — | 0.00 | 0 | ARM_FEASIBLE_RANDOM_NONE |
| local | — | 0.00 | — | — | 0 | NO_FEASIBLE_IN_EITHER_ARM |

**关键判定**：随机臂没有任何真实 100 V 可行解，因此 band1 的`arm_mean − arm_std > random_mean` 判据对本轮所有臂都无定义；`ARM_FEASIBLE_RANDOM_NONE` 只是一项**存在性**差异，不是辐射性能优势。全体 15 次运行在 step>0 之后的可行解为 0，带先验臂相对各自起点的 band1 增益为 0 W，所以本轮 RL 没有改善有效辐射，也没有发现新的拓扑。

**先验成本披露**：

- S1 不是 RL 发现的；响应面为获得 S1 附近可行域共真实求解 3 个候选，耗时 102.6 s。
- 可行起点在 step 0 即已可行，其“首个可行成本”接近 1 次复评；直接与从圆柱出发的搜索成本比较会高估搜索效率，因此本报告同时给出先验成本。
- 混合臂的种子映射是显式的：seed0=圆柱，seed1=S1，seed2=分支候选；这是先验混合，不是同一先验下的重复。

## 6. 最佳真实三维结构与可视化

最佳可行设计的最终形貌图：**`.\runs\official_rl_train\v4_b2_mixed_s2\final_shape.png`**

- 来源：`sac_b2_v3 seed 2`（臂 b2_mixed，种子 2）
- 可行性状态：`PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`
- 来源披露：该结构在 step 0 就已作为初始几何存在（来自真实可行经验库的分支候选），其 band1 不是 RL 搜索发现的；本轮 RL 没有产生优于起点的可行结构。此图是训练收尾自动渲染的真实几何。
- 几何：296400 个 0.1 mm 设计格，hash `ec2790fefa5ce65bec4d`
- 相机：elev=35.264°, azim=-45.0°（Phase 9v 渲染器复用）
- 该设计 best band1 = 221.43 W，T_max = 1735.8 K，首次可行出现在第 0 步

![final_shape](./runs/official_rl_train/v4_b2_mixed_s2/final_shape.png)

## 7. 官方要求尚未核准的事项

1. **包络**：官方只给 D5×H15，未给外扩边界；S1 使用 8×8×15 mm 盒包络，74556 个实体格（25.2%）在 D8 圆柱之外。
2. **电极接触面积/位置**：端点斑块是显式假设，官方未给接触区尺寸与热阻。
3. **电极导热**：按绝热处理，钨电极导热上界约 6267 W（≈22×辐射功率），完整功率账 `INCOMPLETE_RADIATION_ONLY`。
4. **瞬态**：`solve_transient` 用 100 V 收敛场的固定焦耳源，不是每步重解电学；全耦合瞬态未验证。
5. **寿命/蒸发**：未建模。
6. **辐射绝对值**：0-3 μm 净出射只允许同模型相对排序（>2% 差异），不能作官方绝对性能。
7. **求解分辨率**：v4 将动作/筛选/复评格从 0.5 mm 提升到 0.2 mm；v1–v3 与本轮不可直接逐位比较。

## 8. 完整物理与训练日志

- S1 复核：`reports/s1_physics_review.json` / `.md`，脚本 `scripts/verify_s1_physics.py`
- 辐射验证：`reports/band1_radiation_validation.json` / `.md`，脚本 `scripts/validate_band1_radiation.py`
- 响应面：`reports/s1_response_surface.json` / `.md`，脚本 `scripts/build_s1_response_surface.py`
- 可行库：`data/feasible_library/index.json`，种子脚本 `scripts/seed_feasible_library.py`
- v3 台账更正：`reports/v3_experiment_ledger.json` / `.md`
- v4 公平对照：`reports/v4_fair_comparison.json` / `.md`
- v4 训练原始结果：`runs/official_rl_train/v4_experiments/*.json` 与每运行目录（`telemetry.jsonl`、`train.log`、`result.json`、`final_shape.png`、`best_feasible_mask.npy`）

v3 台账：v3 新训练 9 次，复用既有结果 12 份。

## 9. 解释边界（必须与数字一起读）

- 正式 reward 仍为 `None`；本报告的 band1 是**有条件的研究性排序量**。
- 绝不可把 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS` 写成官方可行。
- 绝不可用 SCREEN_ONLY 冷态电阻或 300 W 诊断温度替代 100 V 结论。
- 短路候选（R<1 Ω、辐射>电输入）是投影副作用，已从可行清单剔除。
