# 连续 100 V 温度风险反馈：求解器验证

> 全部来自真实 100 V 电-热-辐射 PDE；无 300 W 数据、无发散温度标签。

## 判定

- T_max_trajectory: **VERIFIED_NUMERICALLY**
- first_hit_time: **VERIFIED_NUMERICALLY**
- pre_hit_heating_rate: **VERIFIED_NUMERICALLY**
- spatial_temperature_field: **VERIFIED_NUMERICALLY**
- energy_ledger: **INCOMPLETE_RADIATION_ONLY**
- steady_state: **NO_FIXED_POINT_AT_100V**
- usable_as_continuous_learning_signal: **True**
- not_usable_as: **official score / evidence of safety / 300 W diagnostic substitute**

## 时间步收敛

| dt (s) | t_hit (s) | 步数 | max dT/dt (K/s) | T_std (K) | q_in/q_out (W) | 能量残差 |
|---:|---:|---:|---:|---:|---:|---:|
| 4.0e-06 | 1.200e-05 | 3 | 3.276e+08 | 489.5 | 2.463e+08/1373 | 1 |
| 2.0e-06 | 1.000e-05 | 5 | 3.276e+08 | 408.1 | 2.463e+08/690.5 | 1 |
| 1.0e-06 | 1.000e-05 | 10 | 3.276e+08 | 408.1 | 2.463e+08/690.5 | 1 |
| 5.0e-07 | 9.500e-06 | 19 | 3.276e+08 | 387.7 | 2.463e+08/569.4 | 1 |
| 2.5e-07 | 9.250e-06 | 37 | 3.276e+08 | 377.5 | 2.463e+08/515.2 | 1 |
| 1.2e-07 | 9.125e-06 | 73 | 3.276e+08 | 372.5 | 2.463e+08/489.6 | 1 |

收敛判定：CONVERGED_AT_DT_LE_2_5E-7；t_hit 全 dt 跨度 2.875000000000014e-06 s；升温率相对跨度 0.000%。

## 与 RL 包装器一致性

{
  "state": "CONFIRMED_OVER_TEMPERATURE",
  "t_hit_agrees": true,
  "dTdt_agrees": true,
  "T_std_agrees": true,
  "wrapper_dt_s": 1e-06,
  "wrapper_q_in_W": 246305418.71921182
}

## 边界

- The rate is a backward-Euler difference quotient; it is only usable after the dt refinement shown here.
- At first hit nearly all input power is still internal energy; q_in >> q_out is physical, not a conservation failure.
- Electrode conduction is NOT modelled (adiabatic), which is conservative for peak temperature but makes the radiation-only ledger incomplete.
- Every candidate is CONFIRMED_OVER_TEMPERATURE; t_hit/rate give continuous RANKING only, never a pass or a formal reward.
