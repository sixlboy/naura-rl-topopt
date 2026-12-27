# 0-3 μm 包围球净出射辐射：独立验证报告

## 结论

| 检查项 | 状态 | 关键数值 | 分级 |
|---|---|---|---|
| C1 光谱积分：0-3 um Planck 分额 | PASS | 7.772e-16 | THEORETICAL |
| C2 视因子矩阵：互易性与行和（稠密/稀疏） | PASS | rel=2.60e-08 row=0.00e+00 | THEORETICAL |
| C3a 凸体自视应接近零 | PASS | selfview=0.0109; escape=0.9968 | PHYSICALLY_FEASIBLE |
| C3b 平行板遮挡：屏蔽后互视必须趋零 | PASS | F 0.1199 -> 0.0000 | PHYSICALLY_FEASIBLE |
| C3c S1 遮挡损失 17.35 % 与几何一致性 | PASS | 0.1721 vs 0.1735 | NUMERICALLY_SOLVED |
| C4a 网格收敛：圆柱代理 0.5 / 0.2 mm | PASS | 0.0082 | NUMERICALLY_SOLVED |
| C4b 网格收敛：S1 自身 0.5 / 0.2 mm（失败项） | FAIL | 12.9242 | UNVERIFIED |
| C5 n_rays / far_field_cells 敏感性 | PASS | n_rays 0.0007; S1 0.0096 | NUMERICALLY_SOLVED |
| C6 能量守恒与完整功率账 | PASS | 5.79e-06 | THEORETICAL |

## 允许进入正式奖励吗？

**有条件允许。** 仅作为同一物理模型、同一粗化规则下的相对排序量；禁止作为绝对官方性能数值或完整功率账。

`usable_as_formal_objective` = **true**

- 辐射求解网格 h <= 0.2 mm（0.5 mm 上 subcell 面积相位伪影达 11.33 %）
- 只比较 > 2 % 的 P_net_band1_W 差异（0.2 mm 相位伪影 1.94 %）
- 稀疏 far_field_cells 的使用必须与已验证案例同规则；ff>=8 时与稠密一致，S1 使用的 ff=4 是已标注近似（小案例偏差约 0.04 %）
- 光谱分额数值积分相对误差 < 1e-4（无量纲积分实测 ~1e-15，直接 λ 积分交叉验证 ~1e-9）
- n_rays 与 far_field_cells 敏感性在 2 % / 1 % 阈值内
- 必须同时报告电极导热 NOT_MODELED 及上界；不得用 P_net_band1_W 代表 total power 或官方最终性能排名
- S1 几何本身为 UNVERIFIED 的折返路径 + 端点电极斑块，进入正式排名前需单独的几何合法性判定

**失败项说明：** C4b is an intentionally failed USAGE test, not a radiation-model failure: coarsening S1 to 0.5 mm destroys its folded topology. It forbids using h=0.5 mm for S1 ranking and is already covered by the h<=0.2 mm condition above.

**射线数建议：** n_rays=4 is admissible only for ranking differences >2 %; on S1 it leaves 401 facets with row sum >1 and shifts P_band1 by 0.96 % vs n_rays=8. For final confirmation use n_rays=8 (row-sum outliers drop to 25, build ~449 s for 124636 facets), which is too slow for an inner RL loop.

## 检查明细

### C1 光谱积分：0-3 um Planck 分额

- 状态：PASS；分级：THEORETICAL；判据：max |rel err| < 1e-4
- value：`{"max_relative_error": 7.771561172376096e-16, "rows": [{"T_K": 1000.0, "F_dimensionless_quad": 0.27322926019498245, "F_lambda_quad": 0.2732292599572461, "F_code": 0.27322926019498256, "rel_err_dimensionless": -4.440892098500626e-16, "rel_err_lambda": -8.700987708110119e-10, "sigma_T4_check": 3.2474245514890754e-11}, {"T_K": 1500.0, "F_dimensionless_quad": 0.5643033961900006, "F_lambda_quad": 0.5643033959498384, "F_code": 0.564303396190001, "rel_err_dimensionless": -7.771561172376096e-16, "rel_err_lambda": -4.2559133994757303e-10, "sigma_T4_check": 3.247402347028583e-11}, {"T_K": 1658.0, "F_dimensionless_quad": 0.6304355379025721, "F_lambda_quad": 0.630435537681014, "F_code": 0.630435537902572, "rel_err_dimensionless": 2.220446049250313e-16, "rel_err_lambda": -3.514364355083899e-10, "sigma_T4_check": 3.247402347028583e-11}, {"T_K": 2000.0, "F_dimensionless_quad": 0.7377894181972413, "F_lambda_quad": 0.7377894180189558, "F_code": 0.7377894181972413, "rel_err_dimensionless": 0.0, "rel_err_lambda": -2.4164825696004755e-10, "sigma_T4_check": 3.2473801425680904e-11}, {"T_K": 3000.0, "F_dimensionless_quad": 0.8899893833639086, "F_lambda_quad": 0.8899893832746887, "F_code": 0.8899893833639086, "rel_err_dimensionless": 0.0, "rel_err_lambda": -1.0024836516464575e-10, "sigma_T4_check": 3.247402347028583e-11}]}`
- evidence：`{"integral": "15/pi^4 * int_x0^inf t^3/(exp(t)-1) dt, x0=hc/(lam_max k T)", "cross_check": "direct quadrature of M_lambda(lambda) over (0,3um) and (3um,inf)", "normalisation": "integral_0^inf = 6.49393940226683 = pi^4/15", "T_K": [1000, 1500, 1658, 2000, 3000]}`
- note：x-substitution is the exact change of variables of the two wavelength integrals and is better conditioned than integrating M_lambda directly (dimensionless error ~1e-15, direct lambda-domain cross-check ~1e-9, limited by the finite wavelength bounds). The series implementation is therefore numerically exact for this band split.

### C2 视因子矩阵：互易性与行和（稠密/稀疏）

- 状态：PASS；分级：THEORETICAL；判据：rel reciprocity < 1e-6; row-sum error < 1e-10
- value：`{"max_reciprocity_relative": 2.602681889237945e-08, "max_row_sum_error": 0.0, "rows": [{"far_field_cells": 0.0, "dense": true, "n_facets": 1200, "nnz": 0.0, "reciprocity_max_abs_W": 1.6543612251060553e-24, "reciprocity_relative": 1.3885180327645017e-16, "row_sum_error": 0.0, "mean_self_view": 0.011437925929706933, "hit_fraction": 0.01140625}, {"far_field_cells": 4.0, "dense": false, "n_facets": 1200, "nnz": 360.0, "reciprocity_max_abs_W": 3.10098685889183e-16, "reciprocity_relative": 2.602681889237945e-08, "row_sum_error": 0.0, "mean_self_view": 0.010195682673524043, "hit_fraction": 0.01015625}, {"far_field_cells": 8.0, "dense": false, "n_facets": 1200, "nnz": 406.0, "reciprocity_max_abs_W": 3.10098685889183e-16, "reciprocity_relative": 2.602681889237945e-08, "row_sum_error": 0.0, "mean_self_view": 0.0113872858818031, "hit_fraction": 0.011354166666666667}, {"far_field_cells": 12.0, "dense": false, "n_facets": 1200, "nnz": 406.0, "reciprocity_max_abs_W": 3.10098685889183e-16, "reciprocity_relative": 2.602681889237945e-08, "row_sum_error": 0.0, "mean_self_view": 0.0113872858818031, "hit_fraction": 0.011354166666666667}, {"far_field_cells": 200.0, "dense": false, "n_facets": 1200, "nnz": 408.0, "reciprocity_max_abs_W": 3.10098685889183e-16, "reciprocity_relative": 2.602681889237945e-08, "row_sum_error": 0.0, "mean_self_view": 0.011437926287236612, "hit_fraction": 0.01140625}]}`
- evidence：`{"geometry": "solid cylinder D5 H15, h=0.5 mm, n_rays=16", "identity": "A_i F_ij = A_j F_ji ; sum_j F_ij + F_i,env = 1", "sparse_ff_values": [4, 8, 12, 200]}`
- note：Dense assembly is symmetric to round-off. The sparse path symmetrises the area-weighted matrix and divides rows by A_i; on this case that leaves a ~1e-8 relative asymmetry (not machine precision) while row sums remain exact. Sparse truncation with ff >= 8 reproduces the dense view factors; ff=4 is the deliberate approximation used for S1.

### C3a 凸体自视应接近零

- 状态：PASS；分级：PHYSICALLY_FEASIBLE；判据：escape efficiency > 0.99
- value：`{"mean_self_view": 0.010874279627700482, "escape_efficiency": 0.9967831889945481, "spurious_occlusion_loss_fraction": 0.0037213167265418207}`
- evidence：`{"geometry": "convex cylinder D5 H15, h=0.5 mm, n_rays=96", "analytic": "P = eps1 F(0-3um) sigma (T^4 - T_env^4) A"}`
- note：A convex body has zero true self-view. The residual ~1 % is the voxel-staircase notch artefact; it does not vanish under refinement (phase9 audit section 4.2), but its effect on net power is <0.5 % because re-absorbed energy is re-emitted.

### C3b 平行板遮挡：屏蔽后互视必须趋零

- 状态：PASS；分级：PHYSICALLY_FEASIBLE；判据：F_shielded / F_unblocked < 0.05
- value：`{"F_shielded": 0.0, "F_unblocked": 0.11989593505859375, "ratio": 0.0, "analytic_unshielded": 0.1107067218864354}`
- evidence：`{"geometries": "plates 4x4 mm, gap 6 mm, with/without full-area shield", "ray_count": 256}`
- note：The ray tracer resolves real geometric occlusion, not only convex escape. The unshielded value is ~8 % above the infinitely-thin analytic square formula because the finite plate thickness adds side-wall reception (phase9 audit section 4.3 reports the same bias).

### C3c S1 遮挡损失 17.35 % 与几何一致性

- 状态：PASS；分级：NUMERICALLY_SOLVED；判据：|delta loss fraction| < 0.02
- value：`{"reported_occlusion_loss_fraction": 0.17354342584724472, "recomputed_uniform_T_fraction": 0.1720896180363388, "absolute_difference_pp": -0.14538078109059271, "area_m2": 0.004636681638658047, "n_facets": 124636, "blocked_electrode_facets": 2, "facet_area_by_axis": [{"axis": "x", "facets": 3038, "area_m2": 0.00011652761895675212, "share_of_area": 0.02513168379664421}, {"axis": "y", "facets": 48506, "area_m2": 0.0017930690664798021, "share_of_area": 0.3867138624191284}, {"axis": "z", "facets": 73092, "area_m2": 0.0027270850259810686, "share_of_area": 0.5881544947624207}], "mean_self_view": 0.3346646334220604, "F_env_mean": 0.6657368805451411, "sparse_nnz": 315118, "P_emit_band1_W": 248.73727573464964, "P_absorbed_W": 50.43556894078581, "P_net_band1_W": 205.93211925766246, "occlusion_loss_W": 42.80509160956552, "row_sum_error_max": 0.49588574860359813, "n_facets_row_error_above_0.01": 401, "mesh": "S1 mask.npy (0.1 mm design) coarsened to 0.5 / 0.2 mm", "T_proxy_K": 1484.2105306228318}`
- evidence：`{"reported_source": "reports/coupled_series_case.json: steady", "decomposition": "radiating facet count / area by normal axis / F_env (escape share) / F self-view (re-absorption share)", "T_proxy": "uniform T_mean of the coupled solve; for a uniform field both p_ref1 and q1 scale with (T^4 - T_env^4) so the loss fraction is essentially temperature-scale invariant"}`
- note：A long folded series path puts ~33 % of each hemisphere onto another part of the structure within the 4-cell cutoff; with eps1=0.35 and multi-bounce radiosity that converts to ~17 % net loss. The independent uniform-T re-solve returns 17.2 %, within 0.15 pp of the reported 17.35 %. CAVEAT: at n_rays=4 the area-weighted symmetrisation leaves 401 facets (~0.32 %) with row sum > 1 (max 1.496); this is an MC/assembly defect, reported rather than hidden because it biases individual facets.

### C4a 网格收敛：圆柱代理 0.5 / 0.2 mm

- 状态：PASS；分级：NUMERICALLY_SOLVED；判据：relative difference < 2 %
- value：`{"relative_difference": 0.008228445547976415, "rows": [{"h_mm": 0.5, "n_facets": 1200, "area_m2": 0.00022990783327259123, "P_net_band1_W": 53.66693653659846, "mean_self_view": 0.01059390711539681}, {"h_mm": 0.2, "n_facets": 7200, "area_m2": 0.00023155937378760427, "P_net_band1_W": 54.108532001616574, "mean_self_view": 0.008038523245829517}]}`
- evidence：`{"geometry": "convex cylinder D5 H15, isothermal 2000 K, n_rays=64, dense", "phase9_context": "0.5 mm subcell area phase artefact 11.33 % vs 0.2 mm 1.94 % (phase9_radiation_objective_audit.md 4.1)"}`
- note：The cylinder proxy changes by <1 % between the two mesh levels, well inside the 1.94 % phase artefact at 0.2 mm. This is the basis for the 'h <= 0.2 mm and only rank differences > 2 %' admission rule.

### C4b 网格收敛：S1 自身 0.5 / 0.2 mm（失败项）

- 状态：FAIL；分级：UNVERIFIED；判据：not admissible; geometry topology changes
- value：`{"relative_difference": 12.92421826131671, "rows": [{"h_mm": 0.5, "n_facets": 1664, "P_band1_W": 14.789492335793721, "build_seconds": 0.01235660002566874}, {"h_mm": 0.2, "n_facets": 124636, "P_band1_W": 205.93211925766246, "build_seconds": 35.68557050009258}], "cells_coarse": 472, "cells_fine": 37249, "expected_coarse_cells_if_topology_preserved": 2371}`
- evidence：`{"model": "mask.npy coarsened k=5 (0.5 mm) and k=2 (0.2 mm); both sparse ff=4, n_rays=4, uniform T proxy"}`
- note：FAILED AS A CONVERGENCE TEST: S1 has 0.2 mm wires on a 0.4 mm pitch. Majority coarsening to 0.5 mm leaves only 472 of the expected ~2371 coarse cells: the folded path is largely destroyed, so the 0.5 mm number is a different object, not a coarser discretisation of S1. Its large apparent change must NOT be quoted as mesh error.

### C5 n_rays / far_field_cells 敏感性

- 状态：PASS；分级：NUMERICALLY_SOLVED；判据：spread < 2 % (n_rays), ff>=8 vs dense < 1 %
- value：`{"small_case_n_rays_rows": [{"n_rays": 4, "P_net_band1_W": 53.60832113606164, "row_sum_error": 0.0, "mean_self_view": 0.012683269262456397}, {"n_rays": 8, "P_net_band1_W": 53.6740494233198, "row_sum_error": 0.0, "mean_self_view": 0.009880549841337134}, {"n_rays": 16, "P_net_band1_W": 53.64753952874682, "row_sum_error": 0.0, "mean_self_view": 0.011437925929706933}], "small_case_n_rays_spread": 0.0007315728576098302, "small_case_far_field_rows": [{"far_field_cells": 4.0, "n_facets": 1200, "nnz": 164, "P_net_band1_W": 53.694123793471874, "relative_vs_dense": 0.00037400513595975404}, {"far_field_cells": 8.0, "n_facets": 1200, "nnz": 184, "P_net_band1_W": 53.67404941710113, "relative_vs_dense": -1.1585987724771485e-10}, {"far_field_cells": 12.0, "n_facets": 1200, "nnz": 184, "P_net_band1_W": 53.67404941710113, "relative_vs_dense": -1.1585987724771485e-10}, {"far_field_cells": 200.0, "n_facets": 1200, "nnz": 184, "P_net_band1_W": 53.67404941710113, "relative_vs_dense": -1.1585987724771485e-10}], "small_case_far_field_spread_ff_ge_8": 1.1585987724771485e-10, "S1_n_rays_rows": [{"n_rays": 4, "far_field_cells": 4, "build_seconds": 35.68557050009258, "n_facets": 124636, "nnz": 315118, "P_band1_W": 205.93211925766246, "P_all_W": 283.07815041588606, "occlusion_loss_fraction": 0.1720896180363388, "mean_self_view": 0.3346646334220604, "row_sum_error_max": 0.49588574860359813, "n_facets_row_error_above_0.01": 401}, {"n_rays": 8, "far_field_cells": 4, "build_seconds": 434.9356126000639, "n_facets": 124636, "nnz": 594624, "P_band1_W": 207.9098174136002, "P_all_W": 285.57972259261356, "occlusion_loss_fraction": 0.164138663898667, "mean_self_view": 0.33486779781899145, "row_sum_error_max": 0.21726279105910673, "n_facets_row_error_above_0.01": 25}], "S1_n_rays_4_vs_8_spread": 0.009603641059330092}`
- evidence：`{"small_case": "cylinder D5 H15, h=0.5 mm, isothermal 2000 K", "S1_case": "mask.npy k=2 (0.2 mm), sparse ff=4, uniform T proxy", "sweep": "n_rays=4/8/16; far_field_cells=4/8/12/200"}`
- note：On the small case the Monte-Carlo answer is stable to <0.1 % across 4/8/16 rays and ff>=8 reproduces the dense solve; ff=4 is the only deliberate truncation (~0.04 % there). S1 is the stress case: its long folded geometry has many near-parallel walls, so the ray count is checked explicitly rather than assumed transferable.

### C6 能量守恒与完整功率账

- 状态：PASS；分级：THEORETICAL；判据：relative energy residual < 1e-4
- value：`{"P_electric_W": 284.062830496624, "P_rad_all_W": 284.06118541125943, "P_rad_band1_W": 206.7757624983269, "band1_share": 0.7279268450526253, "q_in_W": 284.062830496624, "q_out_W": 284.06118541125943, "residual_W": 0.0016450853645437746, "relative_residual": 5.791272873215019e-06, "electrode_conduction_model_W": 0.0, "electrode_conduction_upper_bound_W": 6266.594022732737, "upper_bound_over_P_rad": 22.06071911465151}`
- evidence：`{"source": "reports/coupled_series_case.json steady (100 V, T_max=1658.53 K)", "identity": "P_electric = P_rad_all + P_electrode_conduction + dU/dt", "steady": "dU/dt = 0"}`
- note：The coupled steady solve closes Q_in=Q_out to 5.79e-06 relative: the radiosity/thermal loop is energy conserving. But the electrode contact faces are adiabatic (NOT_MODELED), so P_electrode_conduction is set to 0 by boundary condition, not by physics. An explicit tungsten-pad bound is 6267 W, ~22x the radiated power. The full absolute power ledger is therefore INCOMPLETE; band1 is a trustworthy ranking quantity, not a measured total power balance.

## 失败与保留项（不编造）

- C4b：S1 的 0.5 mm 粗化破坏拓扑（472 个粗胞 vs 预期约 2371），该对照**不是**网格收敛证据，禁止引用其百分比。
- C3c：S1 在 n_rays=4 时有 401 个面元（约 0.32 %）行和 > 1（最大 1.496），来自面积加权对称化 + 少量射线的蒙特卡洛不对称；总量影响需靠 n_rays 对照约束。
- C6：电极导热为 NOT_MODELED，完整功率账不闭合；band1 仅可作排序量。
