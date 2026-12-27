# 第八阶段 · 多热源 / 多冷源工况族的物理定义

> **DEMO / NOT OFFICIAL**。所有数值来自 `v4_audit.json`、`v4_mesh.json` 与 `v4_caseopt.json`，没有手工填写。

## 1. 审计结论：PHYSICALLY SOUND for the 18 audited invariants

- 检查项 **18/18** PASS（P1–P8 沿用第七阶段同一把尺子 + W1–W10 共 10 项 v4 专属不变量）
- 物理模型版本：`heat_fv_v4_three_die_dual_sink+thermoelastic_cst_v1`
- 几何哈希：`f80ff3b6e7746cd1`
- 失败项：无

### 1.1 几何与物理尺寸

| 项目 | 数值 |
|---|---|
| 网格 (nx × ny) | 31 × 21 |
| 单元尺寸 [mm] | 4.000 × 4.000 |
| 厚度 [mm] | 5.000 |
| 节点数 | 651 |
| 设计域节点 | 387 |
| 固定实体 / 固定空 | 184 / 80 |
| 热源节点 | 30 |
| 工作表面节点 | 15 |
| 冷板等效换热系数 [W/m²K] | 4000 / 4000 |
| 冷板有效换热面积 [cm²] | 4.000 |
| 冷却液温度 [K] | 300.0 |
| 额定总功率 [W] | 1.5000 |

### 1.2 区域面积（解析值，非离散计数）

| 区域 | 面积 [mm²] |
|---|---|
| cold_left | 320.000 |
| cold_right | 320.000 |
| base_plate | 480.000 |
| device_band | 416.000 |
| design_domain | 6240.000 |
| source_slot1 | 64.000 |
| source_slot2 | 64.000 |
| source_slot3 | 64.000 |
| isolation_gap1 | 480.000 |
| isolation_gap2 | 480.000 |
| obstacle_1 | 128.000 |
| obstacle_2 | 128.000 |
| obstacle_3 | 128.000 |

### 1.3 v4 专属不变量（W1–W10）

- **W1 PASS** — cooling interfaces exist and are switched by h only
- **W2 PASS** — injected power equals the declared total in every condition
- **W3 PASS** — position / magnitude / sink families are separated
- **W4 PASS** — every condition balances its own energy (per-wall split reported)
- **W5 PASS** — Robin conductance h*A is invariant across the grid family
- **W6 PASS** — nested family is exact integer refinement and copies the lattice masks
- **W7 PASS** — left/right asymmetry is quantified, not assumed away
- **W8 PASS** — design domain holds no source; gaps void; obstacles in mirror pairs
- **W9 PASS** — working surface consistent and R_th == J/Q
- **W10 PASS** — heat leaves through the walls in every condition

### 1.4 冷源切换是通过边界参数实现的

| 工况 | 冷源状态 | Robin 组数 | Dirichlet 钉点数 | Σg [W/K] |
|---|---|---|---|---|
| A1-left | both | 2 | 0 | 3.2000 |
| A2-right | both | 2 | 0 | 3.2000 |
| A3-center | both | 2 | 0 | 3.2000 |
| A4-ends | both | 2 | 0 | 3.2000 |
| A5-uneven | both | 2 | 0 | 3.2000 |
| A6-uniform | both | 2 | 0 | 3.2000 |
| A7-tilt | both | 2 | 0 | 3.2000 |
| A8-centre-heavy | both | 2 | 0 | 3.2000 |
| B1-low | both | 2 | 0 | 3.2000 |
| B2-mid | both | 2 | 0 | 3.2000 |
| B3-high | both | 2 | 0 | 3.2000 |
| C1-left-only | left_only | 1 | 0 | 1.6000 |
| C2-right-only | right_only | 1 | 0 | 1.6000 |
| C3-asym | asymmetric | 2 | 0 | 3.6800 |
| C4-weak | both | 2 | 0 | 0.9600 |

冷源关闭时该侧**不施加任何边界**（不是施加一个固定温度），整个模型没有一处 Dirichlet 钉点，因此冷却液是唯一热汇，其强度是真正的参数。

### 1.5 每个工况各自的能量收支（按冷板分组）

| 工况 | 族 | 输入 [W] | 左板散热 [W] | 右板散热 [W] | 相对误差 | T_max [K] |
|---|---|---|---|---|---|---|
| A1-left | source_position | 1.5000 | 1.0103 | 0.4897 | 0.00e0 | 301.631 |
| A2-right | source_position | 1.5000 | 0.4727 | 1.0273 | 0.00e0 | 301.613 |
| A3-center | source_position | 1.5000 | 0.7414 | 0.7586 | 0.00e0 | 301.794 |
| A4-ends | source_position | 1.5000 | 0.7415 | 0.7585 | 0.00e0 | 301.134 |
| A5-uneven | source_position | 1.5000 | 0.8849 | 0.6151 | 0.00e0 | 301.386 |
| A6-uniform | source_position | 1.5000 | 0.7415 | 0.7585 | 0.00e0 | 301.256 |
| A7-tilt | source_position | 1.5000 | 0.9028 | 0.5972 | 0.00e0 | 301.412 |
| A8-centre-heavy | source_position | 1.5000 | 0.7415 | 0.7585 | 0.00e0 | 301.579 |
| B1-low | total_power | 0.7500 | 0.3707 | 0.3793 | 0.00e0 | 300.628 |
| B2-mid | total_power | 1.1250 | 0.5561 | 0.5689 | 0.00e0 | 300.942 |
| B3-high | total_power | 2.2500 | 1.1122 | 1.1378 | 0.00e0 | 301.883 |
| C1-left-only | sink_switch | 1.5000 | 1.5000 | N/A | 0.00e0 | 302.931 |
| C2-right-only | sink_switch | 1.5000 | N/A | 1.5000 | 0.00e0 | 302.866 |
| C3-asym | sink_switch | 1.5000 | 1.0255 | 0.4745 | 0.00e0 | 301.467 |
| C4-weak | sink_switch | 1.5000 | 0.7454 | 0.7546 | 0.00e0 | 302.357 |

最大相对误差 2.50e-11（机器精度量级）。

### 1.6 左/右不对称：已量化披露，不是被假设掉的

| 网格 | 空设计 A1−A2 [K] | 全实体 A1−A2 [K] |
|---|---|---|
| 30 cells | 0.00000 | 0.00000 |
| 60 cells | -0.03547 | 0.01240 |
| 120 cells | -0.05942 | 0.01861 |
| 240 cells | -0.07376 | 0.02185 |

机制：格域掩膜在 31×21 上完全对称（各区域差异 0 节点），但向细网格复制时的 `floor(k/s)` 映射使最右列只得到 1 个细节点、最左列得到 2 个，于是右侧冷板面薄了一个节点。
曾实现过一个镜像一致的映射并**否决**：它把节点重新分配在中域，使 A1/A2 差异从 0.036 K 恶化到 14.5 K（60 cells），代价远大于它消除的端部效应。
因此本阶段任何左/右差异若小于上表数值，一律不称为真实差异。

## 2. 网格收敛与成对差值不确定度

网格族：30 / 60 / 120 / 240 cells（4 / 2 / 1 / 0.5 mm）。

### 2.1 A4-ends

| 候选 | J(h) 由粗到细 [K] | 阶次 q | T_inf [K] | 能量误差 |
|---|---|---|---|---|
| empty | 2.8830 → 2.8873 → 2.8969 → 2.9045 | 0.05 | 3.1059 | 2.9e-11 |
| full-solid | 1.1359 → 1.1334 → 1.1335 → 1.1339 | 4.00 | 1.1336 | 1.6e-10 |
| rule:H4-slab-fit | 2.1113 → 2.1062 → 2.1073 → 2.1092 | 4.00 | 2.1075 | 1.9e-11 |
| opt:CMA-ES-RBF | 1.7647 → 1.7458 → 1.7387 → 1.7362 | 1.43 | 1.7346 | 1.8e-11 |

成对差值（差值自身的 Richardson 残差作误差棒，而不是任一绝对值的误差）：

| 对比 | 差值 [K] | 不确定度 [K] | 比值 | 判定 |
|---|---|---|---|---|
| full-solid - empty | -1.7634 | 0.2254 | 7.8 | RESOLVED |
| full-solid - rule:H4-slab-fit | -0.9738 | 0.0002 | 5414.0 | RESOLVED |
| full-solid - opt:CMA-ES-RBF | -0.6052 | 0.0053 | 114.6 | RESOLVED |

### 2.2 A6-uniform

| 候选 | J(h) 由粗到细 [K] | 阶次 q | T_inf [K] | 能量误差 |
|---|---|---|---|---|
| empty | 3.6104 → 3.5763 → 3.5694 → 3.5695 | 2.50 | 3.5688 | 2.9e-11 |
| full-solid | 1.2639 → 1.2573 → 1.2556 → 1.2552 | 1.95 | 1.2550 | 1.6e-10 |
| rule:H5-stepped-dominant | 2.4726 → 2.4431 → 2.4350 → 2.4338 | 1.98 | 2.4329 | 2.2e-11 |
| opt:SIMP-MMA | 2.3301 → 2.2869 → 2.2734 → 2.2689 | 1.66 | 2.2669 | 2.4e-11 |

成对差值（差值自身的 Richardson 残差作误差棒，而不是任一绝对值的误差）：

| 对比 | 差值 [K] | 不确定度 [K] | 比值 | 判定 |
|---|---|---|---|---|
| full-solid - empty | -2.3138 | 0.0001 | 18193.1 | RESOLVED |
| full-solid - rule:H5-stepped-dominant | -1.1794 | 0.0015 | 764.9 | RESOLVED |
| full-solid - opt:SIMP-MMA | -1.0178 | 0.0059 | 172.3 | RESOLVED |

### 2.3 C1-left-only

| 候选 | J(h) 由粗到细 [K] | 阶次 q | T_inf [K] | 能量误差 |
|---|---|---|---|---|
| empty | 10.3882 → 10.2029 → 10.1296 → 10.1007 | 1.34 | 10.0818 | 2.7e-11 |
| full-solid | 2.9422 → 2.9315 → 2.9310 → 2.9325 | 4.00 | 2.9314 | 1.6e-10 |
| rule:H5-stepped-dominant | 6.3741 → 6.2390 → 6.1868 → 6.1663 | 1.37 | 6.1535 | 1.9e-11 |
| opt:MultiStart-BESO | 5.7322 → 5.6250 → 5.5844 → 5.5684 | 1.39 | 5.5588 | 2.1e-11 |

成对差值（差值自身的 Richardson 残差作误差棒，而不是任一绝对值的误差）：

| 对比 | 差值 [K] | 不确定度 [K] | 比值 | 判定 |
|---|---|---|---|---|
| full-solid - empty | -7.1987 | 0.0520 | 138.3 | RESOLVED |
| full-solid - rule:H5-stepped-dominant | -3.2559 | 0.0375 | 86.7 | RESOLVED |
| full-solid - opt:MultiStart-BESO | -2.6534 | 0.0297 | 89.2 | RESOLVED |

**体积分数漂移**：格域设计在复制后体分完全不变（各网格相同：是）。节点定义面积按 `n·hx·hy` 随网格缩小，比值恒为 64 = (240/30)²，这是**节点中心离散的固有性质**，不是材料变化；节点集合本身逐位相同（掩膜复制检查）。
