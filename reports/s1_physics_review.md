# S1 真实性复核（v4 第 1 部分）

- 生成时间：2026-11-26 08:53:06
- 解释器：`E:\Apps\Python312\python.exe`
- 总耗时：52.452 s
- 最终判定：**PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS**
- 明确声明：**不是官方可行（not officially feasible）**。

## 已验证 vs 未验证

| 检查项 | grading | 关键实测值 |
|---|---|---|
| 1. 几何/hash/体积 | NUMERICALLY_SOLVED | hash=6da96cdebb6f3aa4910f, cells=296400, 解析=294524.3格 |
| 2. 0.2mm coarsen_guard | NUMERICALLY_SOLVED | phantom=0, topology=True, shortcut=NONE |
| 3. 100V 耦合稳态 | NUMERICALLY_SOLVED | R=35.578031Ω, P=281.072332W, Tmax=1654.710K |
| 4. 独立电学复算 | NUMERICALLY_SOLVED | I=2.810532A, ΣQ=I·U 偏差=1.52e-10, floating=0 |
| 5. T_max / 热点 | NUMERICALLY_SOLVED | material max=1654.710K, hotspot=[4, 0, 0], in_pad=False |
| 6. 电极接触/连通 | NUMERICALLY_SOLVED | blobs={'bottom': 1, 'top': 1}, components=1 |
| 7. D8 包络/投影桥接 | NUMERICALLY_SOLVED | D8 外=74556格, 投影间隙=2→2格, 面内间隙填充=46208格, 冷态R=8.72→5.15Ω |
| 8. 面积/视因子 | NUMERICALLY_SOLVED | facets design=498552, radiating=124634, nnz=315424 |
| 9. 耦合收敛 | NUMERICALLY_SOLVED | ΔTmax=3.818264K, outer=5/5 vs 9/12 |
| 10. 瞬态固定 Q | THEORETICAL | source=FIXED_Q_FROM_100V_COUPLED_STEADY_NOT_RECOUPLED_EACH_STEP, rho比=6.86 (THEORETICAL) |
| 11. 电极导热缺失 | UNVERIFIED | 上界=10455.4W vs P_rad=281.07W (NOT_MODELED) |

## 逐项结论摘要

### check_1_geometry

- grading: `NUMERICALLY_SOLVED`
- 结论：从 mask.npy 重建的几何与规范生成函数逐位一致；296400 是 D5xH15 圆柱在 0.1mm 设计格上的栅格化整数体积（解析圆柱仅 294524.3 格）。

### check_2_coarsen_guard

- grading: `NUMERICALLY_SOLVED`
- 结论：在 0.2mm 求解格上实测 phantom_edges/topology/shortcut；注意这不能替代设计格上的非物理接触检查（见 check_7）。

### check_3_coupled_steady

- grading: `NUMERICALLY_SOLVED`
- 结论：实际重算 100V 稳态：n5/tol1.0 R=35.203479Ω P=284.062830W Tmax=1658.5278K；n12/tol0.2 R=35.578031Ω P=281.072332W Tmax=1654.7095K（v3 Tmax=1658.5278K）。

### check_4_electric_recheck

- grading: `NUMERICALLY_SOLVED`
- 结论：独立复算 I=2.810532118A，ΣQjoule=281.053211794W ≈ I·U=281.053211837W，power_imbalance=1.519e-10，floating=0。

### check_5_temperature_extremes

- grading: `NUMERICALLY_SOLVED`
- 结论：T_max 来自整个实体场；非材料填 T_env=300K 不会抬高峰值。热点位置给出 ijk，并核对是否在电极斑块内。

### check_6_electrode_contact

- grading: `NUMERICALLY_SOLVED`
- 结论：端面接触斑块：设计格 {'bottom': 1, 'top': 1}，粗格 {'bottom': 1, 'top': 1}；端点斑块面积/位置本身是未验证假设。

### check_7_envelope_projection

- grading: `NUMERICALLY_SOLVED`
- 结论：S1 为 8x8x15mm box 包络而非官方默认 D8 圆柱；74556 格实体落在 D8 外。投影新增 48648 格，其中 46208 格填入 x/y 面内折返趟间隙通道；投影前/后最小间隙 2/2 设计格（未缩短），3D 分量 1/1，但等温冷态 R 从 8.724 降到 5.151 Ω (-41.0%)，说明粗格电阻含明显并联/加粗效应；0.2mm 粗格无法分辨 2 格间隙（gap_resolved_by_coarse=False）。

### check_8_surface_area

- grading: `NUMERICALLY_SOLVED`
- 结论：设计格暴露面 498552 个、面积 0.003657449 m²；0.2mm 粗格 124638 个、0.004636738 m²；辐射面 124634，稀疏视因子 nnz=315424。注意稀疏远场截断的视因子行和误差达 0.7573，辐射包围并非严格闭合，属近似模型。

### check_9_steady_convergence

- grading: `NUMERICALLY_SOLVED`
- 结论：两层设置 T_max 差 3.818264 K；外层使用 5/5 与 9/12 次。v3_like 的 5/5 外层已用尽，无法确认该设置完全收敛；紧设置 9/12 在预算内以 dT<0.2K 停止。

### check_10_transient_snapshot

- grading: `THEORETICAL`
- 结论：固定 Q 快照由源码确认；冷热电阻率/功率差异仅为理论估算，未运行全耦合电-热瞬态 PDE，不得冒充实算结果。

### check_11_electrode_conduction

- grading: `UNVERIFIED`
- 结论：电极导热按绝热 NOT_MODELED；上界 10455.4W 远超辐射 284W，故辐射主导的功率收支不保守，不能据此宣称辐射目标可行。

## 最终判定说明

数值上，S1 的 100 V 耦合稳态、逐面焦耳积分、连通性、0.2mm 粗化拓扑均已实测复算；
但以下关键前提未经官方确认或未被建模：

1. 8x8x15 mm **box 包络**不是官方默认 D8 圆柱；存在实体落在 D8 之外。
2. 端面**电极斑块面积与位置**为显式假设（PATH_ENDPOINT_PADS_UNVERIFIED_AREA）。
3. **电极导热 NOT_MODELED**（上界 10455.4 W 远超辐射 284 W），功率收支不保守。
4. 体积投影新增 48648 格可能改变折返趟间隙；粗格 guard 不能替代设计格非物理接触检查。
5. 瞬态为**固定 Q 快照**，未逐步重解电学；全耦合瞬态差异仅为理论估算。
6. v3_like 外层 5/5 已用尽，无法确认该设置完全收敛（紧设置 9/12 收敛，两者 T_max 相差约 3.82 K）。
7. 稀疏远场视因子行和误差约 0.757，辐射包围不完全闭合，是近似模型。
8. 0.2mm 粗格无法分辨 2 设计格（0.2mm）的折返趟间隙，等温冷态 R 因投影下降约 41%，粗格电阻不能替代设计格判断。

因此判定为 **PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS**，不得写为官方可行。
