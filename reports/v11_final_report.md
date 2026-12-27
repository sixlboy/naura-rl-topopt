# v11 最终工程评价报告

生成时间：2026-12-03 17:24:24

**`v9_sac_s2` 暂停工程定型。** 0.1 mm 冷启动已记录 3289.87 K @ 0.760 s，超过 3273.15 K 上限 16.72 K。当前模型下温度不合格，峰值的时间步收敛与实际工况待验证。

形貌、实物差距和验证优先级见 [v11 结构复审](v11_structure_review.md)。

## 1. 0.1 mm 同网格真实复核（v9_sac_s2）

| 项目 | 求解与几何统计结果 |
|---|---:|
| 稳态网格 h | 0.100 mm |
| R / P_in | 14.346 Ω / 697.074 W |
| T_max | 3123.9 K |
| Band1 净辐射 | 623.25 W |
| 0.1 mm 短瞬态峰值 T（dt=0.002 s） | 2371.1 K @ 0.096 s |
| 0.1 mm 时间步检查（dt=0.01 s, 0.1 s） | 峰值 2260.7 K，终点 2444.4 K |
| 0.1 mm 最长已完成记录 | h=0.100 mm，dt=0.0100 s，目标时长=7.000 s，701 步 |
| 0.1 mm 记录峰值 / 终点 T | 3289.9 K @ 0.760 s / 3132.9 K @ 7.010 s |
| 0.1 mm 记录终点稳态判据 | steady_reached=False，尾段波动=0.63 K，入出热功率差占输入比=0.031 |
| 0.2 mm 长瞬态峰值 T | 3142.8 K @ 0.696 s |
| 0.2 mm 长瞬态是否达到稳态 | False |
| 0.2 mm 瞬态末段入出热功率差占输入比 | 0.186 |
| 0.1 mm 短时线性求解器对照 | CG vs LU 采样峰值相对差 0.00000000，CG fallback=0 |
| 非电极实体（旧统计口径） CV_T / P99 | 0.443 / 3017.4 K |
| electrode_region CV_T / P99 | 0.234 / 2181.5 K |
| FE 最大位移 / 应力（0.2 mm） | 0.061 mm / 2.830 GPa |
| FE 小变形假设成立 | False |
| 最小壁厚 / 间隙（0.2 mm） | 0.400 / 0.200 mm |

> 材料 E/ν/α 为文献值，机械固定端为项目假设；FEA 位移/应力是真实求解，但不是官方材料/边界数据。小变形假设不成立时应力数值仅用于相对风险排序。

## 2. 公平对照（四臂 × 3 seed，同 180 步预算）

| 方法 | seeds | 合法动作率 | 最佳 SCREEN R (Ω) | Band1 (W) | 稳态温度裕量 (K) | CV_T | 100 V 稳态筛选通过数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CMA-ES | 3 | 0.024 ± 0.019 | 4.1448 ± 0.0140 | 229.80 ± 0.00 | 1615.4 | 0.170 | 1.0 |
| 新工程约束 SAC | 3 | 0.072 ± 0.025 | 4.0426 ± 0.1585 | 261.43 ± 9.35 | 1496.4 | 0.194 | 3.0 |
| 旧 SAC | 3 | 0.072 ± 0.025 | 4.0426 ± 0.1585 | 261.43 ± 9.35 | 1496.4 | 0.194 | 3.0 |
| 随机搜索 | 3 | 0.070 ± 0.015 | 4.0426 ± 0.1585 | 229.80 ± 0.00 | 1615.4 | 0.170 | 1.0 |

| run | method | seed | Band1 (W) | 裕量 (K) | CV_T | 合法率 | 约束 Critic |
|---|---|---:|---:|---:|---:|---:|---|
| v11_active_cmaes_s0 | CMA-ES | 0 | 229.80 | 1615.4 | 0.170 | 0.050 | False |
| v11_active_cmaes_s1 | CMA-ES | 1 | 229.80 | 1615.4 | 0.170 | 0.006 | False |
| v11_active_cmaes_s2 | CMA-ES | 2 | 229.80 | 1615.4 | 0.170 | 0.017 | False |
| v11_active_new_sac_s0 | 新工程约束 SAC | 0 | 248.70 | 1547.5 | 0.190 | 0.044 | True |
| v11_active_new_sac_s1 | 新工程约束 SAC | 1 | 264.66 | 1482.5 | 0.188 | 0.106 | True |
| v11_active_new_sac_s2 | 新工程约束 SAC | 2 | 270.92 | 1459.3 | 0.204 | 0.067 | True |
| v11_active_old_sac_s0 | 旧 SAC | 0 | 248.70 | 1547.5 | 0.190 | 0.044 | False |
| v11_active_old_sac_s1 | 旧 SAC | 1 | 264.66 | 1482.5 | 0.188 | 0.106 | False |
| v11_active_old_sac_s2 | 旧 SAC | 2 | 270.92 | 1459.3 | 0.204 | 0.067 | False |
| v11_active_random_s0 | 随机搜索 | 0 | 229.80 | 1615.4 | 0.170 | 0.050 | False |
| v11_active_random_s1 | 随机搜索 | 1 | 229.80 | 1615.4 | 0.170 | 0.083 | False |
| v11_active_random_s2 | 随机搜索 | 2 | 229.80 | 1615.4 | 0.170 | 0.078 | False |

### 工程约束进入 Actor 的证据

| 方法 | 约束 Critic | 8 维约束有效率 | 末轮 lambda（hard, thermal, min_cs, min_gap, curv, CV_T, evap, creep） |
|---|---|---:|---|
| CMA-ES | False | — | — |
| 新工程约束 SAC | True | 1.000 | 0.889, 0.100, 0.056, 0.128, 0.351, 0.075, 0.053, 0.149 |
| 旧 SAC | False | — | — |
| 随机搜索 | False | — | — |

日志记录了新 SAC 的 8 个约束乘子更新。策略梯度使用加权约束成本，约束 Critic 使用独立的成本 Bellman 目标。单元测试覆盖约束成本对密集奖励的影响。

### 合法动作率为 0 的排查

- 本轮 12 个 run 均未出现合法动作率 0；无需以零动作率伪装成收敛。

## 3. 稳态筛选 Pareto 排名

Pareto 轴：Band1 ↑、温度裕量 ↑、CV_T ↓、合法动作率 ↑。先取非支配解，再取四个归一化轴的最小值为最大的候选。

| run | Band1 | 裕量 | CV_T | 合法率 | max-min 稳健分 |
|---|---:|---:|---:|---:|---:|
| v11_active_new_sac_s0 | 248.70 | 1547.5 | 0.190 | 0.044 | 0.3880 |
| v11_active_old_sac_s0 | 248.70 | 1547.5 | 0.190 | 0.044 | 0.3880 |
| v11_active_new_sac_s1 | 264.66 | 1482.5 | 0.188 | 0.106 | 0.1489 |
| v11_active_old_sac_s1 | 264.66 | 1482.5 | 0.188 | 0.106 | 0.1489 |
| v11_active_new_sac_s2 | 270.92 | 1459.3 | 0.204 | 0.067 | 0.0000 |
| v11_active_old_sac_s2 | 270.92 | 1459.3 | 0.204 | 0.067 | 0.0000 |
| v11_active_random_s1 | 229.80 | 1615.4 | 0.170 | 0.083 | 0.0000 |

**稳态复核候选**为 `v11_active_new_sac_s0`（新工程约束 SAC, seed 0）。该实验集缺少完整冷启动复核，工程定型待验证。

## 4. 结论

- 新工程约束 SAC 与旧 SAC 的 Band1 均值差为 +0.000 W。在 180 步预算下两者设计结果未出现可分辨优势；约束已进入梯度和乘子更新，但本轮不足以证明性能超越。
- 新旧 SAC 的 100 V 稳态复评几何序列逐项相同，涉及种子 [0, 1, 2]。
- 随机 / CMA-ES 的最佳 Band1 均值分别为 229.80 / 229.80 W，低于两种 SAC；但合法动作率非零，之前“0 合法动作”的旧结论来自一次性单步协议，不是本环境的结构性限制。
- 0.1 mm 和 0.2 mm 冷启动记录同时改变了空间网格与时间步。0.1 mm 短时步长检查未覆盖峰值，现有数据无法分离两项的影响。
- 旧瞬态文件的入出热功率差未扣除内能积累，含储能的守恒残差在这些文件中未知。

## 5. 诚信边界

- Best band1 is from a REAL 100 V coupled electro-thermal-radiation re-check on the run's own accepted design, not from a surrogate.
- SCREEN_ONLY resistance is reported separately and never used as the official performance metric.
- Masked thermal-tier engineering constraints remain unmeasured; they are not filled with zero physics.
- CMA-ES and random share the same 12-D action authority, fixed global electrode, start design, curriculum and step budget.
- 0.1 mm 冷启动记录来自 `v11_transient_0p1mm_full_7s.json`，实际结束于 7.010 s。峰值需在过冲窗口做时间步收敛复核。
- The active experiment set uses a REAL diagnostic 300 W temperature field to measure CV_T / evaporation / creep costs; masked components are still never filled with invented values.
- 本轮 180 步是同预算工程验证；它验证的是约束确实进入训练与可比较性，不是宣称已经超过历史 900 步训练的绝对性能纪录。
