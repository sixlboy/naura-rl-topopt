# 公式—代码一致性与物理守恒核验报告

> 生成时间：2026-11-25 10:41:43　schema：`official_rl.formula_audit/1`
> 本报告由 `scripts/build_formula_report.py` 直接调用真实审计代码生成；
> 所有数值均为独立数值实验输出，不是人工抄录。

## 1. 公式—代码映射表

| 公式 | 代码实现 | 单位 | 保真度 / 边界 |
|---|---|---|---|
| `div[sigma(T) grad phi] = 0` | `official3d.electric.solve_electric (FV harmonic face conductance)` | phi in V, sigma in S/m | L1 SCREEN_ONLY isothermal / L3 coupled sigma(T) |
| `J = -sigma grad phi` | `official3d.electric.solve_electric (face flux g*dV, pad_current)` | A/m^2 (face integral gives A) | same solve as phi |
| `q_J = sigma |grad phi|^2` | `official3d.electric.solve_electric (q per cell, face split)` | W per cell; q_volumetric() -> W/m^3 | same solve; unit tag W_PER_CELL vs W_PER_M3 is enforced |
| `P_in = integral q_J dV = U I = U^2/R` | `ElectricSolution.power_imbalance / joule_integral_W` | W | exact discrete identity ~1e-14 |
| `rho cp dT/dt = div(k grad T) + q_J` | `official3d.thermal.solve_transient (backward Euler)` | W/m^3 source, K state | L3 / DIAGNOSTIC_300W_NOT_OFFICIAL |
| `steady: -div(k grad T) = q_J - radiative/electrode loss` | `official3d.thermal.solve_steady + radiation.RadiationModel.solve` | W/m^3, W | 300 W prescribed power is DIAGNOSTIC; 100 V has no steady state |
| `F(0-3um,T) = blackbody Planck band fraction` | `official3d.materials.planck_band_fraction` | dimensionless | blackbody spectrum only; NOT tungsten effective output |
| `V_analytic = pi (D/2)^2 H` | `OfficialSpec.volume_m3` | m^3 -> mm^3 | analytic 294.5243 mm^3 |
| `V_design = n_cells * (0.1mm)^3` | `official3d.multires3d.design_grid / VoxelGrid.volume` | mm^3 | 296400 cells = 296.400 mm^3 (integer equality constraint) |

## 2. 电功率恒等式（100 V）

> 四个 R 只用于恒等式测试，分属不同温度/模型，**不是同一工况的物理性能**。

| R (Ω) | 依据 | P=U²/R (W) | U·I (W) | 相对误差 | PASS |
|---|---|---:|---:|---:|:---:|
| 0.008038 | SCREEN_ONLY 300 K | 1244090.5698 | 1244090.0000 | 4.6e-07 | ✅ |
| 0.009402 | SCREEN_ONLY 300 K | 1063603.4886 | 1063600.0000 | 3.28e-06 | ✅ |
| 3.774 | 0-D feasibility estimate | 2649.7085 | 2649.7100 | 5.5e-07 | ✅ |
| 3.034 | 0.5 mm field estimate | 3295.9789 | 3295.9800 | 3.3e-07 | ✅ |

## 3. 黑体 0–3 μm 波段分数

> 仅为黑体光谱比例，**不是钨的有效输出**。

| T (K) | F(0–3 μm) |
|---:|---:|
| 2500.0 | 0.834367 |
| 3000.0 | 0.889989 |
| 3273.15 | 0.910345 |

单调性：True

## 4. 体积三口径

```json
{
  "schema": "official_rl.volume_conventions/1",
  "analytic_billet_mm3": 294.524311,
  "analytic_expected_mm3": 294.5243112740431,
  "design_lattice_cells": 296400,
  "design_lattice_mm3": 296.4,
  "solve_lattice_0p5mm_mm3": 300.0,
  "design_vs_analytic_pct": 0.636854,
  "envelope_diameter_cells": 80,
  "note": "the integer equal-volume constraint is enforced on the 0.1 mm DESIGN lattice; analytic and solve-lattice volumes are reported separately, never substituted",
  "pass": true
}
```

## 5. 真实 PDE 功率守恒

```json
{
  "schema": "official_rl.electric_conservation/1",
  "solve_mesh_hash": "sha256:60587d464545d045486464b8ce1d6169",
  "n_cells": 2400,
  "R_Ohm": 4.060000000000066e-05,
  "P_integral_W": 246305418.71921182,
  "P_UI_W": 246305418.71920782,
  "P_U2R_W": 246305418.71920782,
  "P_from_volumetric_W": 246305418.71921185,
  "relative_errors": {
    "integral_vs_UI_rel": 0.0,
    "integral_vs_U2R_rel": 0.0,
    "volumetric_vs_cell_rel": 0.0
  },
  "current_imbalance": 0.0,
  "pass": true
}
```

## 6. 热瞬态与删失语义

- 方程：`rho cp dT/dt = div(k grad T) + q_J` → `official3d.thermal.solve_transient`
- 有限时域未超温：finite horizon without hitting 3273.15 K is RIGHT_CENSORED, not a steady-state PASS
- 100 V 无稳态解：`True`
- 官方 T_max：`None`（无收敛解即 `null`）

## 7. 完整性声明

| 项目 | 值 |
|---|---|
| 官方 100 V 未修改 | True |
| 3273.15 K 上限未修改 | True |
| 钨材料物性未修改 | True |
| 等体积约束未修改 | True |
| 正式 reward 未产出 | True |

结论：全部公式—代码映射与数值恒等式经独立代码核验；离散体积守恒不得宣称为官方解析体积严格守恒；辐射/寿命未验证前正式 reward 保持 `None`。
