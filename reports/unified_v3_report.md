# v2 负结果归因、三维物理可行性与 v3 针对性改进：统一报告

> 生成时间：2026-11-26 01:09:40　所有数值由真实实验/求解报告读取；本报告不产出正式 reward。

## 0. 冻结口径与证据等级

- 官方条件：100 V DC、钨材料、3273.15 K 温度上限、0.1 mm 设计格、整数等体积 296400 cells、固定两端面电极；正式 reward 为 `None`。
- 证据等级：`THEORETICAL`（闭式推导）、`NUMERICALLY_SOLVED`（真实 PDE 且守恒检查通过）、`PHYSICALLY_FEASIBLE`（硬约束 + 可信 100 V 温度均通过）、`UNVERIFIED`（关键假设或证据缺失）。
- `SCREEN_ONLY` 的 0.5 mm 等温 R 只用于排序，不是官方电阻、不是官方性能，也不得升级为可行性结论。
- D8 外扩包络、端点接触斑块、稀疏辐射近似均显式标注，不能冒充官方条件。

## 1. 独立三维物理可行域（不依赖 RL）

- 官方设计域可行：**UNVERIFIED**
- 外扩域串联路径电学：**PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS**
- 100 V 完整耦合稳态：**PHYSICALLY_FEASIBLE_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS**

### 三类结构

| 结构 | 整数格 | 连通块 | 电极斑块 | 电学状态 | R(Ω) | 功率残差 | 0.2mm phantom | 0.5mm 保持 | 包络 |
|---|---|---|---|---|---|---|---|---|---|
| S0_initial_billet | 296400/296400 | 1 | {"bottom": 1, "top": 1} | NUMERICALLY_SOLVED | 4.22267e-05 | 7.61365e-14 | 0 | 是 | OFFICIAL |
| S1_series_path | 296400/296400 | 1 | {"bottom": 1, "top": 1} | NUMERICALLY_SOLVED | 5.189151 | 2.6035e-08 | 0 | 否 | UNVERIFIED |
| S2_barrel | 296400/296400 | 1 | {"bottom": 1, "top": 1} | NUMERICALLY_SOLVED | 4.22267e-05 | 7.61365e-14 | 0 | 是 | UNVERIFIED |

直线导体标度检查：**是**
（R∝L/A；方形截面边长翻倍使面积变四倍，R 约变为 1/4）

### S1 外扩串联结构的真实 100 V 耦合尝试

- 网格：0.2 mm；辐射：sparse_view_factors，far_field_cells=4，n_rays=4，facets=124634，nnz=315424；等级：NUMERICALLY_SOLVED_APPROXIMATE_RADIATION。
- 整数格目标：296400；投影 exact=是；粗化拓扑保持=是。
- 稳态状态：OK；T_max=1658.527812 K；R=35.203479 Ω；P=284.06283 W；能量残差=5.79127e-06。
- 固定源快照瞬态：T_max=1653.382317 K；t_cap=—；源模型=FIXED_Q_FROM_100V_COUPLED_STEADY_NOT_RECOUPLED_EACH_STEP；不是每步重解电场的全耦合瞬态。
- 若状态为 `OVER_TEMPERATURE`，T_max 必须留空，不得把发散迭代温度写成稳态温度。

## 2. v2 负结果归因

- B: PBRS R-term is zero on >80% of steps; the calibrated interval covers all visited R, so no electrical progress signal remains.
- C: lambda_thermal reaches its configured upper bound while the thermal cost is constant=1 on every confirmed-over-temp design; the dual variable is not differentiating designs.
- C: aux heads receive real masked labels on every update, but the encoder/actor inputs are detached in sac_core.update; there is no shared-encoder gradient conflict by construction.

### v3 模块隔离

| 组 | n | 最佳 SCREEN R | 合法率 | 去重几何 | Phi_R=0 | λ_thermal max | 辅助头均值 | 官方可行 | PDE |
|---|---|---|---|---|---|---|---|---|---|
| A: Model A (original SAC) | 3 | 0.005525 | 0.6985 | 1397 | — | — | — | 0 | 2000 |
| B: Model B (PBRS, v2) | 3 | 0.005779 | 0.705667 | 1411.333333 | 0.909667 | — | 0 | 0 | 2000 |
| B2: B2 (physics-anchored ramp PBRS only) | 3 | 0.006411 | 0.790833 | 1581.666667 | 0.000833 | — | 0 | 0 | 2000 |
| C1: C1 (PBRS + constraint critic only) | 3 | 0.004357 | 0.6155 | 1231 | 0.866 | 50 | 0 | 0 | 2000 |
| C2: C2 (PBRS + auxiliary heads only) | 3 | 0.005779 | 0.705667 | 1411.333333 | 0.906268 | — | 5.470697 | 0 | 2000 |
| C3: Model C3 (full constraint + aux, v2) | 3 | 0.004357 | 0.6155 | 1231 | 0.865985 | 50 | 5.50431 | 0 | 2000 |
| GLOBAL: Global search | 1 | 0.007484 | 0.8895 | 1779 | — | — | — | 0 | 6616 |
| RANDOM: Random search | 3 | 0.004849 | 0.596833 | 1193.666667 | — | — | — | 0 | 2000 |
| STANDARD: SAC-standard | 1 | 0.005085 | 0.842 | 1684 | — | — | — | 0 | 2000 |

主退化归因：**CONSTRAINT_CRITIC_DOMINANT_AUX_ZERO_EFFECT**

> C1（仅约束 Critic）与 C3（约束 Critic + 多任务辅助）在三个随机种子上的最佳 SCREEN R、合法动作率和去重几何数逐位相同；这直接证明辅助头在 detached latent 上训练，对策略轨迹没有可测影响。C 的退化由约束 Critic 单独复现。

### 针对性 PBRS 修复（非新增架构）

- 版本：pbrs-v1-af699ceb4e；模式：ramp（仍为有界势函数，不是无界 dense reward）。
- 下界来自真实最小 R=4.06e-05 Ω；上界来自理论目标 R=9.215457 Ω。
- 修复理由：v1 interval calibration made Phi_R exactly zero on 87-95% of visited states (reports/v2_attribution_audit.json); a bounded monotone potential is required to restore the electric signal
- 完整性：mode=ramp is still potential-based shaping with gamma=0.99 and term_clip=1; no official voltage, temperature limit, material property, volume rule or formal reward is changed; the theory endpoint is NOT an official feasibility claim

## 3. 连续 100 V 温度风险反馈

- T_max 轨迹：VERIFIED_NUMERICALLY
- 首次超温时间：VERIFIED_NUMERICALLY
- 超温前升温率：VERIFIED_NUMERICALLY
- 空间温度场：VERIFIED_NUMERICALLY
- 能量收支：INCOMPLETE_RADIATION_ONLY（电极导热未建模，辐射-only）
- 稳态：NO_FIXED_POINT_AT_100V
- 可用作连续学习排序信号：是
- 不得用作：正式评分、安全证明、300 W 诊断替代品。

## 4. 七问必答

### Q1 当前官方物理条件下是否找到可信可行结构？

**判定：YES_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS**

> 澄清：官方设计域内仍为 `UNVERIFIED`，没有发现满足全部官方硬约束的结构。这里的条件性 YES 只表示在显式标注的 D8 外扩包络与端点接触假设下，三维结构通过了真实 100 V 稳态耦合求解；不得升级为官方可行性结论。

```json
{
  "official_domain_feasible": "UNVERIFIED",
  "series_coupled_status": "OK",
  "series_coupled_T_max_K": 1658.5278123773912,
  "series_coupled_temperature_limit_K": 3273.15,
  "official_feasible_structures_in_all_rl_runs": 0
}
```

### Q2 如果没有，主要瓶颈在哪里？

**判定：TOPOLOGY_ACTION_AND_ENVELOPE_ASSUMPTIONS_FIRST: a conditional 3-D structure passes 100 V, but it needs an unverified D8 envelope and endpoint-contact assumption; official-domain representation is the bottleneck**

```json
{
  "physics": {
    "official_domain_feasible": "UNVERIFIED",
    "expanded_domain_series_path": "PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS",
    "official_100v_steady_state": "PHYSICALLY_FEASIBLE_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS",
    "reason": "D8 envelope and endpoint contact are not official, so no official-domain feasibility claim is made. Under those explicit assumptions the S1 0.2 mm model has a real 100 V coupled steady state below 3273.15 K with sparse-radiation approximation; it is PHYSICALLY_FEASIBLE only conditionally. The fixed-Q transient is a snapshot, not a fully recoupled transient proof."
  },
  "coupled": "OK"
}
```

### Q3 Model B 的改善是否具有可重复性？

**判定：EFFECTIVE_INFO_SUPPORTED_PERFORMANCE_NOT**

```json
{
  "A": {
    "best_screen_R_Ohm": 0.00552539,
    "valid_action_ratio": 0.6985,
    "n_distinct_geometry_candidates": 1397.0
  },
  "B": {
    "best_screen_R_Ohm": 0.0057793,
    "valid_action_ratio": 0.70566667,
    "n_distinct_geometry_candidates": 1411.33333333
  },
  "B_beats_random": false
}
```

### Q4 Model C 的性能退化主要来自哪个模块？

**判定：CONSTRAINT_CRITIC_DOMINANT_AUX_ZERO_EFFECT**

```json
{
  "comparison_keys": [
    "best_screen_R_Ohm",
    "valid_action_ratio",
    "n_distinct_geometry_candidates"
  ],
  "model_B_reference": {
    "best_screen_R_Ohm": 0.0057793,
    "valid_action_ratio": 0.70566667,
    "n_distinct_geometry_candidates": 1411.33333333
  },
  "C1_constraint_only": {
    "best_screen_R_Ohm": 0.0043569,
    "valid_action_ratio": 0.6155,
    "n_distinct_geometry_candidates": 1231.0
  },
  "C2_aux_only": {
    "best_screen_R_Ohm": 0.0057793,
    "valid_action_ratio": 0.70566667,
    "n_distinct_geometry_candidates": 1411.33333333
  },
  "C3_full": {
    "best_screen_R_Ohm": 0.0043569,
    "valid_action_ratio": 0.6155,
    "n_distinct_geometry_candidates": 1231.0
  },
  "B2_ramp_pbrs": {
    "best_screen_R_Ohm": 0.00641062,
    "valid_action_ratio": 0.79083333,
    "n_distinct_geometry_candidates": 1581.66666667
  },
  "C3_degraded_vs_B": true,
  "C1_degraded_vs_B": true,
  "C2_degraded_vs_B": false,
  "C1_identical_to_C3_per_seed": true,
  "primary_C_degradation": "CONSTRAINT_CRITIC_DOMINANT_AUX_ZERO_EFFECT"
}
```

### Q5 连续 100 V 物理风险反馈是否可用？

**判定：USABLE_FOR_CONTINUOUS_RANKING_ONLY**

```json
{
  "T_max_trajectory": "VERIFIED_NUMERICALLY",
  "first_hit_time": "VERIFIED_NUMERICALLY",
  "pre_hit_heating_rate": "VERIFIED_NUMERICALLY",
  "spatial_temperature_field": "VERIFIED_NUMERICALLY",
  "energy_ledger": "INCOMPLETE_RADIATION_ONLY",
  "steady_state": "NO_FIXED_POINT_AT_100V",
  "usable_as_continuous_learning_signal": true,
  "not_usable_as": "official score / evidence of safety / 300 W diagnostic substitute"
}
```

### Q6 修正后的 RL 是否在同预算下优于随机搜索？

**判定：NO**

```json
{
  "random_best_screen_R": 0.0048489,
  "beats_random": {
    "B": false,
    "C1": false,
    "C2": false,
    "C3": false,
    "B2": false
  }
}
```

### Q7 下一步应优先改进什么？

**判定：TOPOLOGY_ACTION_AND_ENVELOPE_ASSUMPTIONS_FIRST: a conditional 3-D structure passes 100 V, but it needs an unverified D8 envelope and endpoint-contact assumption; official-domain representation is the bottleneck**

## 5. 复现命令

```powershell
$PY = 'E:/Apps/Python312/python.exe'
& $PY scripts/physics_feasibility_benchmark.py
& $PY scripts/coupled_series_case.py
& $PY scripts/audit_v2_attribution.py
& $PY scripts/audit_continuous_thermal_signal.py
& $PY scripts/run_rl_experiments.py --config configs/train_ablation_v3.yaml --skip-existing
& $PY scripts/analyze_v3_ablation.py
& $PY scripts/build_unified_report.py
```

## 6. 完整性声明

- 未修改官方 100 V、3273.15 K、钨物性、0.1 mm 等体积整数约束。
- 未把 `SCREEN_ONLY` 提升为官方指标，未把 D8/端点接触假设升级为官方可行性。
- 未把 300 W 诊断冒充 100 V 结果，未把发散温度写成稳态温度。
- 正式 reward 保持 `None`；v1/v2 数据与 checkpoint 未被覆盖。
