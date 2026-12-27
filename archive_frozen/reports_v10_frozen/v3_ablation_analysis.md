# v3 消融与统一归因分析

> 生成：2026-11-26 01:09:29　预算：2000 步/方法　所有数值来自真实结果 JSON，SCREEN_ONLY 不是官方指标。

## 等预算分组统计

| 组 | seeds | 最佳 SCREEN R (Ω) | 合法动作率 | 去重几何 | 100V 可行 | Phi_R=0 | λ_thermal max | PDE | 墙钟(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A Model A (original SAC) | 3 | 0.00552539 | 0.6985 | 1397 | 0 | — | — | 2000 | 1572.65 |
| B Model B (PBRS, v2) | 3 | 0.0057793 | 0.705667 | 1411.33 | 0 | 0.909667 | — | 2000 | 1550.11 |
| B2 B2 (physics-anchored ramp PBRS only) | 3 | 0.00641062 | 0.790833 | 1581.67 | 0 | 0.00083333 | — | 2000 | 1953.94 |
| C1 C1 (PBRS + constraint critic only) | 3 | 0.0043569 | 0.6155 | 1231 | 0 | 0.866 | 50 | 2000 | 1841.44 |
| C2 C2 (PBRS + auxiliary heads only) | 3 | 0.0057793 | 0.705667 | 1411.33 | 0 | 0.906268 | — | 2000 | 1930.39 |
| C3 Model C3 (full constraint + aux, v2) | 3 | 0.0043569 | 0.6155 | 1231 | 0 | 0.865985 | 50 | 2000 | 1604.33 |
| GLOBAL Global search | 1 | 0.00748354 | 0.8895 | 1779 | 0 | — | — | 6616 | 3488.74 |
| RANDOM Random search | 3 | 0.0048489 | 0.596833 | 1193.67 | 0 | — | — | 2000 | 1314.93 |
| STANDARD SAC-standard | 1 | 0.00508531 | 0.842 | 1684 | 0 | — | — | 2000 | 1533.13 |

## 七问判定

### q1_official_feasible_structure

**YES_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS**

```json
{
  "official_domain_feasible": "UNVERIFIED",
  "series_coupled_status": "OK",
  "series_coupled_T_max_K": 1658.5278123773912,
  "series_coupled_temperature_limit_K": 3273.15,
  "official_feasible_structures_in_all_rl_runs": 0
}
```

### q2_main_bottleneck

**TOPOLOGY_ACTION_AND_ENVELOPE_ASSUMPTIONS_FIRST: a conditional 3-D structure passes 100 V, but it needs an unverified D8 envelope and endpoint-contact assumption; official-domain representation is the bottleneck**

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

### q3_model_B_repeatability

**EFFECTIVE_INFO_SUPPORTED_PERFORMANCE_NOT**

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

### q4_model_C_degradation_module

**CONSTRAINT_CRITIC_DOMINANT_AUX_ZERO_EFFECT**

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

### q5_continuous_thermal_signal

**USABLE_FOR_CONTINUOUS_RANKING_ONLY**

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

### q6_corrected_rl_beats_random

**NO**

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

判据：mean(best_screen_R) - seed std > random mean at equal 2000-step budget; SCREEN_ONLY ranking only

### q7_next_step_priority

**TOPOLOGY_ACTION_AND_ENVELOPE_ASSUMPTIONS_FIRST: a conditional 3-D structure passes 100 V, but it needs an unverified D8 envelope and endpoint-contact assumption; official-domain representation is the bottleneck**

## 边界

best_screen_R is SCREEN_ONLY. No official score exists while radiation/lifetime are UNVERIFIED and no official 100 V design converges below 3273.15 K.
