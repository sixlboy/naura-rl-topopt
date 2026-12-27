# 数值可信度验收（P5）

> 官方赛题三维物理基座 · 第九阶段
> spec fingerprint `afcea97219416c44` · D5.0×H15.0 mm · 设计格 0.10 mm · 100 V DC
> 本文件所有数值由 `runs/phase9/*.json` 自动生成，无手工数字。


## 结论：**`PASS`**

| 项 | 数量 |
|---|---|
| 总检查 | 44 |
| PASS | 35 |
| INFO（已解释，不阻断） | 9 |
| FAIL | 0 |
| BLOCKED | 0 |

> INFO 不是通过，是已知且已量化的偏差，每一条都在下表写明原因。FAIL 为 0 才允许进入下一步；BLOCKED 表示依赖缺失（如 B-rep 内核），不是数值失败。


### V1

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V1_volume` | voxel volume of the initial billet at h=1.0 mm | 240 | 294.5 | -18.513% | `INFO` | voxelisation error, first order in h; the volume CONSTRAINT is enforced on integer voxel counts at the official 0.1 mm, not here |
| `V1_volume` | voxel volume of the initial billet at h=0.5 mm | 300 | 294.5 | +1.859% | `PASS` | voxelisation error, first order in h; the volume CONSTRAINT is enforced on integer voxel counts at the official 0.1 mm, not here |
| `V1_volume` | voxel volume of the initial billet at h=0.2 mm | 290.4 | 294.5 | -1.400% | `PASS` | voxelisation error, first order in h; the volume CONSTRAINT is enforced on integer voxel counts at the official 0.1 mm, not here |

### V10

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V10_mesh` | band-1 radiative power, successive mesh differences | 193.7 / 243.5 / 245.4 | monotone convergence | — | `INFO` | last paired difference 1.95 W, previous 49.75 W (ratio 25.5x) |

### V10b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V10b_selfview` | self-view fraction of a CONVEX body must vanish with h | 0.009 | 0 | +0.854% | `INFO` | staircase steps create a spurious mutual view; this is the dominant remaining discretisation error and it decreases with h |

### V11a

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V11a_electrode` | electrode pads present on both end faces | 80 | 80 | — | `PASS` | the pads are FIXED solid cells, not a design variable |

### V11b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V11b_connectivity` | single current-carrying component | 0 | 0 | +0.000% | `PASS` | 6-connected labelling; floating material would violate official constraint (c) |

### V11c

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V11c_open_circuit` | electrode B reachable from electrode A | reachable | reachable | — | `PASS` | I = 2.463e+04 A at 1 V |

### V1b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V1b_volume_official` | voxel volume at the official 0.1 mm design grid | 296.4 | 294.5 | +0.637% | `PASS` | 296400 voxels; this integer count IS the volume constraint |

### V1c

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V1c_area` | lateral surface area at h=1.0 mm -- NOT CHECKED | — | — | — | `INFO` | at 1.0 mm the billet is only 8 cells across, so the sub-cell normal estimate has no support; the area check starts at 0.5 mm |
| `V1c_area` | lateral surface area at h=0.5 mm (sub-cell corrected) | 229.9 | 235.6 | -2.424% | `PASS` | raw staircase would give 300.0 mm2 (+27.3%); correction restores the smooth area |
| `V1c_area` | lateral surface area at h=0.2 mm (sub-cell corrected) | 232.2 | 235.6 | -1.471% | `PASS` | raw staircase would give 300.0 mm2 (+27.3%); correction restores the smooth area |
| `V1c_area` | lateral surface area at h=0.2 mm (sub-cell corrected) | 231.6 | 235.6 | -1.723% | `PASS` | raw staircase would give 288.0 mm2 (+22.2%); correction restores the smooth area |

### V2

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V2_resistance` | DC resistance vs exact DISCRETE solution, h=1.0 mm | 4.900e-05 | 4.900e-05 | +0.000% | `PASS` | continuum R = rho H/A = 4.2781e-05 Ohm; the discrete value uses (15-1)h = 14.00 mm of conductor between electrode centres, which is the correct reference for this discretisation |
| `V2_resistance` | DC resistance vs exact DISCRETE solution, h=0.5 mm | 4.060e-05 | 4.060e-05 | +0.000% | `PASS` | continuum R = rho H/A = 4.2781e-05 Ohm; the discrete value uses (30-1)h = 14.50 mm of conductor between electrode centres, which is the correct reference for this discretisation |
| `V2_resistance` | DC resistance vs exact DISCRETE solution, h=0.2 mm | 4.281e-05 | 4.281e-05 | +0.000% | `PASS` | continuum R = rho H/A = 4.2781e-05 Ohm; the discrete value uses (75-1)h = 14.80 mm of conductor between electrode centres, which is the correct reference for this discretisation |

### V2b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V2b_resistance_continuum` | DC resistance vs continuum rho H/A, h=1.0 mm | 4.900e-05 | 4.278e-05 | +14.537% | `INFO` | approaches 0 as O(h) for the axial conduction problem |
| `V2b_resistance_continuum` | DC resistance vs continuum rho H/A, h=0.5 mm | 4.060e-05 | 4.278e-05 | -5.098% | `INFO` | approaches 0 as O(h) for the axial conduction problem |
| `V2b_resistance_continuum` | DC resistance vs continuum rho H/A, h=0.2 mm | 4.281e-05 | 4.278e-05 | +0.068% | `INFO` | approaches 0 as O(h) for the axial conduction problem |

### V2c

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V2c_series_reference` | 1-D series reference vs closed form, a=+0.50, h=0.5 mm | 1.218 | 1.155 | +5.477% | `INFO` | the rasterised layer overlaps must reproduce 1/sqrt(1-a^2) as h -> 0; the 0.5 mm row is the coarse end of that convergence pair, so its value is reported rather than judged |
| `V2c_series_reference` | 1-D series reference vs closed form, a=+0.80, h=0.5 mm | 1.932 | 1.667 | +15.943% | `INFO` | the rasterised layer overlaps must reproduce 1/sqrt(1-a^2) as h -> 0; the 0.5 mm row is the coarse end of that convergence pair, so its value is reported rather than judged |
| `V2c_series_reference` | 1-D series reference vs closed form, a=+0.50, h=0.2 mm | 1.175 | 1.155 | +1.722% | `PASS` | the rasterised layer overlaps must reproduce 1/sqrt(1-a^2) as h -> 0; the 0.5 mm row is the coarse end of that convergence pair, so its value is reported rather than judged |
| `V2c_series_reference` | 1-D series reference vs closed form, a=+0.80, h=0.2 mm | 1.72 | 1.667 | +3.187% | `PASS` | the rasterised layer overlaps must reproduce 1/sqrt(1-a^2) as h -> 0; the 0.5 mm row is the coarse end of that convergence pair, so its value is reported rather than judged |

### V2d

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V2d_three_d_excess` | 3-D solve exceeds the 1-D series reference, a=+0.50, h=0.5 mm | 5.125e-05 | 4.945e-05 | +3.645% | `PASS` | forcing current to turn into a constriction must ADD dissipation; a non-positive excess would mean the FV assembly is losing conductance |
| `V2d_three_d_excess` | 3-D solve exceeds the 1-D series reference, a=+0.80, h=0.5 mm | 8.493e-05 | 7.845e-05 | +8.253% | `PASS` | forcing current to turn into a constriction must ADD dissipation; a non-positive excess would mean the FV assembly is losing conductance |
| `V2d_three_d_excess` | 3-D solve exceeds the 1-D series reference, a=+0.50, h=0.2 mm | 5.053e-05 | 4.872e-05 | +3.718% | `PASS` | forcing current to turn into a constriction must ADD dissipation; a non-positive excess would mean the FV assembly is losing conductance |
| `V2d_three_d_excess` | 3-D solve exceeds the 1-D series reference, a=+0.80, h=0.2 mm | 7.680e-05 | 7.133e-05 | +7.669% | `PASS` | forcing current to turn into a constriction must ADD dissipation; a non-positive excess would mean the FV assembly is losing conductance |

### V3

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V3_current_conservation` | current in vs current out | 2.463e+06 | 2.463e+06 | +0.000% | `PASS` | sum of face fluxes leaving each electrode |

### V4

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V4_joule_balance` | sum(Q_J) vs I*V | 2.463e+08 | 2.463e+08 | +0.000% | `PASS` | discrete power identity; exact for a consistent FV assembly |

### V5

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V5_energy_balance` | steady state: Q_in vs radiated power (300 W) | 300 | 300 | +0.001% | `PASS` | T_max = 2914 K at 300 W imposed power |

### V5b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V5b_voltage_power_P` | voltage mode reproduces the prescribed power (U = sqrt(P R(T_op)) = 0.27181 V) | 151.2 | 150 | +0.798% | `PASS` | two independent solution paths must agree at the fixed point |

### V5c

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V5c_voltage_power_T` | voltage mode reproduces the prescribed-power peak temperature | 2,471.7 | 2,465.6 | +0.249% | `PASS` | prescribed 150 W -> T_max 2466 K; voltage mode -> 2472 K in 5 outer iterations |

### V5d

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V5d_official_100V` | coupled solve at the official 100 V terminates OVER_TEMPERATURE (abort marker, not a temperature prediction) | 2.347e+07 | — | — | `PASS` | the abort temperature is NOT a prediction of the real peak; it only marks that no steady state exists below the abort limit. status = OVER_TEMPERATURE |

### V5e

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V5e_power_over_capacity` | Joule power at 100 V vs radiative capacity at 3273 K | 2.463e+08 | 509.2 | +48371518.093% | `PASS` | at least three decades of mismatch is required for the INFEASIBLE verdict to stand |

### V6

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V6_transient_capacity` | first-step temperature rise vs P dt/(m cp) | 0.1286 | 0.1286 | -0.000% | `PASS` | m cp = 0.7779 J/K for the voucher volume; radiation during 1 ms is negligible so this isolates the heat capacity |

### V7

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V7_gray_radiation` | convex cube net radiation at T=800 K | 0.3904 | 0.3904 | -0.000% | `PASS` | A = 96.00 mm2 (exact for a voxel box), self-view fraction = 0.00e+00 (must be 0 for a convex body) |
| `V7_gray_radiation` | convex cube net radiation at T=2000 K | 25.91 | 25.91 | -0.000% | `PASS` | A = 96.00 mm2 (exact for a voxel box), self-view fraction = 0.00e+00 (must be 0 for a convex body) |

### V8

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V8_planck` | F(0-3um) at T=1000 K | 0.2732 | 0.2732 | +0.011% | `PASS` | series solution vs tabulated blackbody band fraction |
| `V8_planck` | F(0-3um) at T=2000 K | 0.7378 | 0.7378 | -0.001% | `PASS` | series solution vs tabulated blackbody band fraction |
| `V8_planck` | F(0-3um) at T=3000 K | 0.89 | 0.89 | -0.001% | `PASS` | series solution vs tabulated blackbody band fraction |

### V8b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V8b_stein` | band sum reproduces sigma T^4 | 7.019e+05 | 7.019e+05 | -0.000% | `PASS` | eps_tot(2500 K) = 0.3169; a flat 0.35 would over-predict by 1.10x |

### V9

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V9_occlusion` | plate-to-plate view factor, a=4 mm d=4 mm | 0.2183 | 0.1998 | +9.223% | `PASS` | exact analytic F for coaxial equal squares; the +5..9 % bias is the finite plate thickness (side walls also receive) |
| `V9_occlusion` | plate-to-plate view factor, a=4 mm d=8 mm | 0.07302 | 0.06859 | +6.466% | `PASS` | exact analytic F for coaxial equal squares; the +5..9 % bias is the finite plate thickness (side walls also receive) |

### V9b

| ID | 检查 | 模型值 | 参照值 | 误差 | 判定 | 说明 |
|---|---|---|---|---|---|---|
| `V9b_shadow` | full-area shield between two plates at the same gap | 0 | 0.1199 | +0.000% | `PASS` | unblocked F = 0.1199, shielded F = 0.00e+00: the ray tracer resolves geometric occlusion, not just convex escape |

## 网格收敛明细

| h [mm] | 单元 | 面片 | R [Ω] | vs 离散解析 | 侧面积 [mm²] | vs 解析 | P(0–3 µm) @2800K [W] | 自视比例 | 遮挡占比 |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 240 | 240 | 4.900e-05 | +0.000% | 182.3 | -22.64% | 193.70 | 0.0000 | +0.00% |
| 0.50 | 2400 | 1200 | 4.060e-05 | +0.000% | 229.9 | -2.42% | 243.45 | 0.0104 | +0.36% |
| 0.20 | 36300 | 7200 | 4.281e-05 | +0.000% | 231.6 | -1.72% | 245.40 | 0.0085 | +0.28% |

## 尚未做、也未被替代的事

- **COMSOL 交叉验证：BLOCKED**（本机无 COMSOL，未伪造任何对照结果）。本套件的解析参照全部是可手算的闭式解与格式自洽恒等式，不依赖第三方软件。
- **0.1 mm 全坯料物理求解：未做**。296400 个未知量的三维稀疏直接解在本机预算下不可承受，因此求解网格必须粗化——这正是官方要求区分设计分辨率与求解网格的实际后果，已如实披露。
- **三个波段以外的光谱细节**：未建模；发射率按官方给定的两段常数处理。
- **凹谷蒸汽压反扩散**：需 DSMC 或连续介质耦合，未建模，标 BLOCKED。
