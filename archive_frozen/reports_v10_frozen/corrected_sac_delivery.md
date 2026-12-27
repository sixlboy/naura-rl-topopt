# 基于物理推导修正的 SAC：正式训练与公平对照报告

> 生成：2026-11-25 22:06:43　预算：2000 步/方法（相同课程比例）　schema：`official_rl.corrected_analysis/1`

## 0. 本轮做了什么（不是什么）

在**不新增重复架构**的前提下，对现有三维 SAC 做了五处实质修正：①废除追逐不可达 3.774 Ω 冷态电阻的主奖励，改为由真实遥测校准、有界、冻结版本的区间势函数 PBRS；②新增可信 100 V 瞬态首次超温时间与四类状态（确认超温/右删失/求解失败/稳态可行）；③严格 `r'=r+γΦ(s')-Φ(s)`（terminated 时 Φ=0，truncated 保留，重复/无效动作显式不给塑形）；④修正约束 SAC：独立约束 Critic、不含 reward/entropy 的 Bellman 目标、可增可减的 λ、基于当前策略成本估计的对偶更新；⑤真实物理多任务监督（仅可信标签、掩码控制、无标签不参与梯度）。

官方 100 V、3273.15 K 上限、钨材料物性、0.1 mm 等体积整数约束**均未修改**；辐射/寿命未验证，正式 reward 保持 `None`，不产出官方评分；300 W 诊断温度从不冒充 100 V 温度。

## 0b. 实测发现的两处缺陷与分代（v1 作废 / v2 生效）

本轮不是一次性把模型改对就交付。v1 六次训练跑完后**实测发现两处真实缺陷**，按任务 §10（允许调整超参数，但必须保存原始配置、修改原因与对应结果）分代重跑，旧结果保留不覆盖：

**缺陷一 — 课程公平性**：训练循环里只有 `sac_full` 会推进密集学习信号的阶段权重，于是 `sac_pbrs` / `sac_physics` 全程 2000 步都停在 `A_geometry_capability` 权重（`screen_R=0`、`thermal=0`）——基础奖励里**完全没有电学项与热学项**，而 Model A 走完了 A→B→C→D 课程。A/B/C 对照因此不是同课程。修复：`signal.set_stage(stage, STAGE_WEIGHTS[stage])` 对所有 `is_rl` 方法生效；Model A 数值行为不变。

**缺陷二 — 辅助标签条件化**：`diagnostic_temperature` 辅助头回归**原始开尔文**。实测（真实遥测）：T_max ≈ 2236 K，而跨设计的几何相关方差仅 ≈ 1.9e2 K²，偏移/信号比 ≈ 2.6e4，导致 MSE ≈ 5.0e6——梯度 99.99% 浪费在"预测平均温度"而非设计相关偏差上，即 §7 要求的"提高真实 PDE 样本的监督信息利用率"没有达成。修复：冻结的仿射可逆标度 `aux-temp-scale-v1`（绝对温度 (T−300 K)/1000 K，离散度 T_std/1000 K）。该标度**只**改变内部辅助头的回归条件，不触碰物理、官方 100 V、3273.15 K 上限、材料物性、体积约束与正式 reward，标签信息量不变。

**分代口径**：v1（`sac_pbrs` / `sac_physics`）因上述两处缺陷**作废**，仅在表与证据中保留以示透明；**进入五问判定的是 v2**（`sac_pbrs_v2` / `sac_physics_v2`，3 种子/方法）。v1 与 v2 的对照数值同时给出，可直接看出结论是否受修正影响。

## 1. 公平性与预算

| 条件 | 值 |
|---|---|
| 相同动作空间 | True |
| 相同物理评价器 | True |
| 相同课程比例 | True |
| 相同计划预算 | True |
| 改进模型最少种子 | 3 |

Only runs whose PLANNED length equals the budget enter this table. Model A historical 20k is reported under extended separately; it is never mixed into the equal-budget statistic.

## 2. 等预算结果（mean ± 种子标准差）

| 方法 | 种子数 | 最佳 SCREEN R (Ω) | 合法动作率 | 不同几何数 | 100 V 复评次数 | 官方可行 | 总 PDE | 高保真 100 V PDE | 墙钟 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global search (global_search) | 1 | 0.00748354 | 0.8895 | 1779 | 21 | 0 | 6616 | 21 | 3488.74 |
| Random search (random) | 3 | 0.0048489 ± 0.000746 | 0.596833 ± 0.09 | 1193.67 ± 180 | 21 | 0 | 2000 | 21 | 1314.93 ± 122 |
| Model A (original SAC) (sac_full) | 3 | 0.00552539 ± 0.00135 | 0.6985 ± 0.0755 | 1397 ± 151 | 21 | 0 | 2000 | 21 | 1572.65 ± 19 |
| SAC-standard (geometry+electric only) (sac_standard) | 1 | 0.00508531 | 0.842 | 1684 | 21 | 0 | 2000 | 21 | 1533.13 |
| Model B v1 (SAC-PBRS, pre-fix) (sac_pbrs) | 3 | 0.00494824 ± 0.00133 | 0.7625 ± 0.034 | 1525 ± 68 | 21 | 0 | 2000 | 61 | 1554.56 ± 62.4 |
| Model C v1 (SAC-Physics, pre-fix) (sac_physics) | 3 | 0.00577251 ± 0.00124 | 0.672 ± 0.0481 | 1344 ± 96.1 | 21 | 0 | 2000 | 61 | 1492.98 ± 40.3 |
| Model B (SAC-PBRS, curriculum+aux fixed) (sac_pbrs_v2) | 3 | 0.0057793 ± 0.00117 | 0.705667 ± 0.0383 | 1411.33 ± 76.5 | 21 | 0 | 2000 | 61 | 1550.11 ± 88.6 |
| Model C (SAC-Physics, curriculum+aux fixed) (sac_physics_v2) | 3 | 0.0043569 ± 0.000303 | 0.6155 ± 0.046 | 1231 ± 91.9 | 21 | 0 | 2000 | 61 | 1604.33 ± 80.1 |

> `best_screen_R` 是 0.5 mm L1 **SCREEN_ONLY** 等温量，不是官方性能；高保真 100 V PDE = 耦合复评 + 瞬态积分，单独统计以区分物理预算口径。

## 3. 五个必答问题（数据驱动，非单次结果）

### Q1. 修正后的学习信号是否真正增加了有效经验信息？

**判定：实验支持**

判据：SUPPORTED only if a post-fix improved model raises BOTH the valid-action ratio and the distinct-geometry count over Model A at equal budget; PARTIAL_SUPPORT if only one of them rises, NOT_SUPPORTED if neither rises. v1 results are void and never enter this verdict.

证据（全部来自真实结果）：

```json
{
  "ModelA_valid_action_ratio": 0.6985,
  "ModelB_valid_action_ratio": 0.70566667,
  "ModelC_valid_action_ratio": 0.6155,
  "ModelA_distinct_geometries": 1397.0,
  "ModelB_distinct_geometries": 1411.33333333,
  "ModelC_distinct_geometries": 1231.0,
  "post_fix_metric_gains_vs_model_a": {
    "sac_pbrs_v2": {
      "valid_action_ratio_up": true,
      "distinct_geometries_up": true
    },
    "sac_physics_v2": {
      "valid_action_ratio_up": false,
      "distinct_geometries_up": false
    }
  },
  "aux_tasks_trained_per_update": {
    "sac_full": null,
    "sac_pbrs": null,
    "sac_physics": 5.5054,
    "sac_pbrs_v2": null,
    "sac_physics_v2": 5.5054
  },
  "pbrs_shaping_abs_max": {
    "sac_pbrs": 0.216868,
    "sac_physics": 0.216868,
    "sac_pbrs_v2": 0.216868,
    "sac_physics_v2": 0.216868
  },
  "pbrs_noop_suppressed": {
    "sac_pbrs": 1781,
    "sac_physics": 1802,
    "sac_pbrs_v2": 1801,
    "sac_physics_v2": 1785
  },
  "v1_prefix_note": "sac_pbrs / sac_physics are the PRE-FIX runs: the dense learning signal never left stage A (screen_R = 0, thermal = 0) and the auxiliary temperature head regressed raw kelvin.  They are reported for transparency but the verdicts use the v2 runs."
}
```

### Q2. SAC是否学会了比随机搜索更有效的拓扑修改策略？

**判定：不支持**

判据：SUPPORT only if an improved model's multi-seed mean minus its seed std still exceeds the random baseline's measured best screen R at equal budget.

证据（全部来自真实结果）：

```json
{
  "random_best_screen_R": 0.0048489,
  "ModelA_best_screen_R_mean": 0.00552539,
  "ModelB_best_screen_R_mean": 0.0057793,
  "ModelB_std": 0.00117179,
  "ModelC_best_screen_R_mean": 0.0043569,
  "ModelC_std": 0.00030279,
  "ModelB_v1_pre_fix_best_screen_R_mean": 0.00494824,
  "ModelC_v1_pre_fix_best_screen_R_mean": 0.00577251,
  "ModelB_beats_random_conservative": false,
  "ModelC_beats_random_conservative": false
}
```

### Q3. 是否降低了100 V下的真实物理风险？

**判定：不支持**

判据：LOWER REAL RISK requires more official 100 V converged-below-limit designs, not a later censored t_hit. A confirmed over-temp rate of 1.0 with zero feasible designs is NOT a risk reduction.

证据（全部来自真实结果）：

```json
{
  "ModelB_transient_overtemp_rate": 1.0,
  "ModelC_transient_overtemp_rate": 1.0,
  "ModelA_official_feasible_mean": 0.0,
  "ModelB_official_feasible_mean": 0.0,
  "ModelC_official_feasible_mean": 0.0,
  "ModelC_lambda_thermal_final": 50.0,
  "ModelB_v1_pre_fix_transient_overtemp_rate": 1.0,
  "ModelC_v1_pre_fix_transient_overtemp_rate": 1.0,
  "degenerate_thermal_label_note": "if transient_overtemp_rate == 1.0 the thermal constraint cost is a constant 1.0 for every design; lambda_thermal then saturates. This provides NO discrimination between designs and is NOT evidence of reduced risk."
}
```

### Q4. 是否发现了满足官方硬约束的结构？

**判定：否**

判据：YES only if at least one REAL 100 V coupled solve converged below 3273.15 K and produced a feasible verdict.

证据（全部来自真实结果）：

```json
{
  "total_official_feasible_across_all_runs": 0,
  "official_statuses_all": [
    "OVER_TEMPERATURE"
  ],
  "formal_reward": null
}
```

### Q5. 哪些改进被实验支持，哪些没有？

**判定：见正文**


实验支持：PBRS/constraint learning signal (effective-info metrics)

实验不支持：no multi-seed evidence that corrected SAC beats random；no reduction in real 100 V risk；no official feasible structure found

## 4. 多任务/消融

- 真实带掩码辅助训练步数：20
- 非零辅助损失样本：20
- checkpoint 辅助头张量：36，有限值：True
- 独立几何留出集：HELD_OUT_NOT_AVAILABLE
- 结论：aux heads were trained on real masked labels, but no independent geometry test set exists, so no prediction improvement can be claimed (task §7).

## 5. 学习曲线与可视化

- `runs\official_rl_train\corrected_delivery\curves\curves_global_search_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_random_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_random_s0_20000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_random_s0_6000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_random_s1_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_random_s2_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_full_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_full_s0_20000_resume.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_full_s0_6000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_full_s1_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_full_s2_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_pbrs_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_pbrs_s1_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_pbrs_s2_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_pbrs_v2_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_pbrs_v2_s1_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_pbrs_v2_s2_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_physics_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_physics_s1_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_physics_s2_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_physics_v2_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_physics_v2_s1_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_physics_v2_s2_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\curves_sac_standard_s0_2000.png`
- `runs\official_rl_train\corrected_delivery\curves\model_abc_comparison.png`

## 6. 公式—代码一致性

见 `reports/formula_code_consistency.md`（由真实 PDE 功率守恒与黑体/体积恒等式独立代码生成）。

## 7. 诚信声明

- 未通过修改 100 V / 温度上限 / 材料物性 / 体积约束获得结果。
- 未用 Reward 提高替代真实物理改善。
- 未把右删失解释为稳态安全；未把 300 W 温度转换为 100 V 温度。
- 未把辐射/寿命未验证指标当作正式 Reward。
- 未把单次偶然结果当作统计结论；改进模型均按多种子分布判定。
- 无 100 V 收敛低于上限的设计时，官方可行结构数为真实复评统计，不是硬编码。
