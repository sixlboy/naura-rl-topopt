# 蒸发与寿命模型审计（P4）：符号冲突未解决

> 官方赛题三维物理基座 · 第九阶段
> spec fingerprint `afcea97219416c44` · D5.0×H15.0 mm · 设计格 0.10 mm · 100 V DC
> 本文件所有数值由 `runs/phase9/*.json` 自动生成，无手工数字。


## 1. 官方字面公式与物理符号冲突

官方形式 `gamma = A exp(-B/T)`，`A = 3.900e+08 g/(cm²·s)`，印刷值 `B = -1.0230e+05 K`。**但只有 `B = +1.0230e+05 K` 才能复现官方图 1 的读数。**

| T [K] | 官方字面 (B<0) [g/cm²/s] | 物理符号 (B>0) [g/cm²/s] | 官方图 1 读数 | 字面/读数 | 物理/读数 | 两变体 log10 比 |
|---|---|---|---|---|---|---|
| 2000 | 6.386e+30 | 2.382e-14 | 1.000e-14 | 6.386e+44 | 2.38 | 44.4 |
| 2500 | 2.304e+26 | 6.603e-10 | 1.000e-10 | 2.304e+36 | 6.60 | 35.5 |
| 3000 | 2.515e+23 | 6.048e-07 | 6.000e-07 | 4.191e+29 | 1.01 | 29.6 |

**状态：`EVAP_SIGN_UNRESOLVED`。** Official prints B = -1.023e5 but only B = +1.023e5 reproduces figure 1. The literal reading is retained and reported; the physical one is used for all quantitative work and every number derived from it is flagged.


> Lifetime scales as 1/gamma_e, so a sign error changes the life by ~1e30. No absolute life figure can be declared credible until the official answers.


**处理原则**：两种来源同时保留、数值差异如实列出、不静默修正官方公式。所有定量工作使用 `physical_sign`，但每一个由它派生的结论都带标记。


## 2. 质量损失率（在诊断工况温度场上）

| 量 | 值 |
|---|---|
| 工况 T_max | 2913.9 K |
| 总蒸发率 | 4.9579e-10 kg/s = 4.9579e-07 g/s |
| 面积平均通量 | 1.9000e-06 kg/(m²·s) |
| 辐射面积 | 260.95 mm² |
| 面片温度 min/mean/max | 2899.6 / 2901.4 / 2913.8 K |

## 3. 寿命：只给区间，不给结论

| 候选 L_i 定义 | 失效质量分数 | 时间 [s] | 时间 [h] | 时间 [年] |
|---|---|---|---|---|
| diameter | 36.0% | 4.2151e+06 | 1170.9 | 0.1336 |
| height | 20.0% | 2.3417e+06 | 650.5 | 0.0742 |
| equivalent_diameter | 36.0% | 4.2151e+06 | 1170.9 | 0.1336 |

- 区间：**650.5 – 1170.9 h**（跨度 1.80×），状态 `LIFETIME_DEFINITION_AMBIGUOUS`。
- 若改用官方字面符号，寿命是 1.542e-28 h —— 一个荒谬到可以一眼判伪的数。两者都不被宣布为寿命评分。
- **本轮不宣布任何最终寿命**：EVAP_SIGN unresolved and L_i undefined: no design life is declared. Only the ratio between variants and the range across candidate scales are reported.


## 4. 官方 200 µm / 500 µm 起伏的独立失效机理

| 量 | 值 | 说明 |
|---|---|---|
| 验证网格 h | 50 µm | 每周期 10.0 个单元，0.1 mm 设计格只有 5 个，制造网格无法分辨 |
| 起伏幅值 / 周期 | 200 / 500 µm | 官方给定 |
| 面积比（数值） | 1.0476 |  |
| 面积比（解析） | 1.3207 | 积分 sqrt(1+slope^2) 的精确值 |
| 面积比误差 | -20.67% | 网格仍偏细于解析曲线 |
| 体积比（起伏/平面） | 1.0000 | 起伏不改变材料体积 |
| 自视比例（起伏） | 0.0527 | 起伏面互视，平面为 0 |
| 单位面积逃逸功率（起伏） | 6.342e+05 W/m² |  |
| 单位面积逃逸功率（平面） | 6.468e+05 W/m² |  |
| 仅由面积放大的蒸发增强 | 1.0476× | 起伏使表面积增加约 4.8% |

> 起伏的**独立失效机理**不是更大的面积，而是**局部曲率导致的互视与遮蔽**：平面自视严格为 0，起伏面出现非零自视，逃逸概率下降，同时凹谷处蒸发产物更难离开。本轮只量化了面积与互视两项；**凹谷蒸汽压反扩散**需要 DSMC 或连续介质耦合，未建模，标 BLOCKED。
