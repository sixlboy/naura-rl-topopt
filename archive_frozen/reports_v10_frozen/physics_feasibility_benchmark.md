# 官方三维物理可行域：独立基准

> 不依赖 RL，不预设最终形状；所有数值由真实 PDE/几何代码生成。

## 判定

- 官方设计域内可行结构：**UNVERIFIED**
- 外扩设计域串联路径：**PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS**
- 100 V 完整耦合稳态：**PHYSICALLY_FEASIBLE_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS**

D8 envelope and endpoint contact are not official, so no official-domain feasibility claim is made. Under those explicit assumptions the S1 0.2 mm model has a real 100 V coupled steady state below 3273.15 K with sparse-radiation approximation; it is PHYSICALLY_FEASIBLE only conditionally. The fixed-Q transient is a snapshot, not a fully recoupled transient proof.

## 关键发现

- S1: a 3-D series conductor with exact official integer volume, one connected component and one contact blob per electrode was NUMERICALLY_SOLVED at 100 V; R = 5.189 Ohm.
- S1 topology survives 0.2 mm coarsening (0 phantom edges, R=5.151 Ohm), but NOT 0.5 mm (False, SOLVE_FAILED).
- Straight-wire R~L/A check: PASS
- S1 at the 0.2 mm solver mesh has a CREDIBLE 100 V coupled steady state under the explicitly UNVERIFIED D8/endpoint assumptions: R=35.203 Ohm, P=284.063 W, T_max=1658.5 K < 3273.15 K, radiative energy imbalance=5.79e-06. This is NUMERICALLY_SOLVED with approximate sparse radiation, not an official-domain proof.
- Fixed-Q snapshot transient from ambient: T_max=1653.3823167188518 K, t_cap=None, steady_reached=False, source=FIXED_Q_FROM_100V_COUPLED_STEADY_NOT_RECOUPLED_EACH_STEP; it is not a fully recoupled transient.

## 结构逐项

### S0_initial_billet

- 依据：OFFICIAL_D5_ENVELOPE；包络状态：OFFICIAL
- 整数体积：296400/296400 (True)；解析体积 294.524311 mm³，格点体积 296.4 mm³
- 连通：True（1 块）；电极：True；端面接触斑块：{'bottom': 1, 'top': 1}；无并联接触：True
- 最窄间隙/导体：9.0/2.0 cells；迂曲度 1.0
- 0.1 mm 电阻：4.2226720647776485e-05 Ω（NUMERICALLY_SOLVED），功率 236816874.4007671 W；功率守恒残差 7.613648769827119e-14
- 粗化：0.2 mm phantom=0, R=4.1029702970299575e-05 Ω；0.5 mm topology=True, NUMERICALLY_SOLVED

### S1_series_path

- 依据：D8_BOX_ENVELOPE_UNVERIFIED / ENDPOINT_CONTACT_UNVERIFIED；包络状态：UNVERIFIED
- 整数体积：296400/296400 (True)；解析体积 294.524311 mm³，格点体积 296.4 mm³
- 连通：True（1 块）；电极：True；端面接触斑块：{'bottom': 1, 'top': 1}；无并联接触：True
- 最窄间隙/导体：2.0/2.0 cells；迂曲度 247.94630872483222
- 0.1 mm 电阻：5.1891512645466245 Ω（NUMERICALLY_SOLVED），功率 1927.0974674938811 W；功率守恒残差 2.6035047061068954e-08
- 粗化：0.2 mm phantom=0, R=5.15092920733913 Ω；0.5 mm topology=False, SOLVE_FAILED

### S2_barrel

- 依据：D8_BOX_ENVELOPE_UNVERIFIED / ENDPOINT_CONTACT_UNVERIFIED；包络状态：UNVERIFIED
- 整数体积：296400/296400 (True)；解析体积 294.524311 mm³，格点体积 296.4 mm³
- 连通：True（1 块）；电极：True；端面接触斑块：{'bottom': 1, 'top': 1}；无并联接触：True
- 最窄间隙/导体：9.0/2.0 cells；迂曲度 1.0
- 0.1 mm 电阻：4.2226720647776485e-05 Ω（NUMERICALLY_SOLVED），功率 236816874.4007671 W；功率守恒残差 7.613648769827119e-14
- 粗化：0.2 mm phantom=0, R=4.14400000000027e-05 Ω；0.5 mm topology=True, NUMERICALLY_SOLVED

## S1 的 100 V 耦合求解（条件性）

- 结构：S1_series_path / D8 box / endpoint pads (UNVERIFIED)；网格 0.2 mm。
- 辐射：sparse_view_factors，far_field_cells=4，n_rays=4，facets=124634，nnz=315424，等级 NUMERICALLY_SOLVED_APPROXIMATE_RADIATION。
- 稳态：OK；T_max=1658.5278123773912 K；R=35.20347940087762 Ω；P=284.062830496624 W；能量残差=5.791272873215019e-06。
- 固定源瞬态：FIXED_Q_FROM_100V_COUPLED_STEADY_NOT_RECOUPLED_EACH_STEP；T_max=1653.3823167188518 K；t_cap=None；steady_reached=False。
- 仅在 D8 包络与端点接触假设下成立；不是官方域可行性证明。

## 直线导体标度

- L=20 cells, w=1 cells: R_solved=0.002128 Ω, R_analytic=0.00224 Ω, 误差=-5.000%
- L=40 cells, w=1 cells: R_solved=0.004368 Ω, R_analytic=0.00448 Ω, 误差=-2.500%
- L=20 cells, w=2 cells: R_solved=0.000532 Ω, R_analytic=0.00056 Ω, 误差=-5.000%
- L=40 cells, w=2 cells: R_solved=0.001092 Ω, R_analytic=0.00112 Ω, 误差=-2.500%

标度检查：True（R∝L/A）

## 边界与限制

D8 envelope and endpoint contact are not official, so no official-domain feasibility claim is made. Under those explicit assumptions the S1 0.2 mm model has a real 100 V coupled steady state below 3273.15 K with sparse-radiation approximation; it is PHYSICALLY_FEASIBLE only conditionally. The fixed-Q transient is a snapshot, not a fully recoupled transient proof.

- D8 外扩包络与端点电极接触均为 `UNVERIFIED` 假设，不能冒充官方条件。
- 0.5 mm 粗格无法保持细线拓扑；0.2 mm 全表面辐射面元数超过稠密灰体求解上限。
- 未把任何发散迭代温度写成稳态温度；未把 300 W 诊断写成 100 V 结果。
