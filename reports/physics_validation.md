# 物理可信度验证报告

- 日期：2026-11-20
- 状态：热学/拓扑 **DONE**；力学 **DONE（DEMO 验证）**；高保真 COMSOL **BLOCKED**

## 1. 热学验证（实测，`python -m naura_topopt validate`）

`runs/validate_20261120_161708/validation_report.json`：**11/11 PASS**

| 检查 | 状态 | 实测细节 |
|---|---|---|
| `thermal_analytic_slab` | PASS | 离散 Laplacian 残差 0.00e+00 |
| `thermal_heat_balance` | PASS | 净残差 −5.23e−12（热量守恒） |
| `thermal_units_K` | PASS | 平均温度 300.14 K，全部有限 |
| `thermal_grid_refinement` | PASS | 加密序列 300.2365 → 300.1427 → 300.1358 K（收敛） |
| `topology_volume_fraction` | PASS | 0.400000 |
| `topology_fixed_regions` | PASS | 固定实体/空洞掩码生效 |
| `topology_filter_mass` | PASS | 常数保持误差 2.22e−16 |
| `topology_projection_gradient` | PASS | 投影梯度 FD 误差 9.17e−11 |
| `topology_filter_chain_rule` | PASS | 链式求导相对误差 3.62e−13 |
| `topology_adjoint_gradient_vs_fd` | PASS | 伴随 vs FD 最大相对误差 2.93e−3（J=19.6） |
| `optimization_invalid_rejected` | PASS | 求解失败设计被拒绝 |

说明：热求解器为节点中心有限体积、界面导热谐平均（通量守恒），Dirichlet 对称消元；DEMO 边界含底部定温 + 顶部对流，稳态问题适定。

## 2. 热–结构 FEM（新增，`physics/mechanics.py`）

实现：CST 三角形单元（每个四边形拆 2 个），2D 线弹性，平面应力/应变可选，SIMP 弹性模量插值，热应变 `α(T−T_ref)I`，平衡残差仅在自由 DOF 上计算（固定 DOF 为约束反力）。

`tests/physics/test_mechanics.py`（5 项全 PASS）：

| 测试 | 验证内容 | 结果 |
|---|---|---|
| `uniform_no_expansion_is_zero_stress` | T=T_ref → 零应力/零位移 | PASS |
| `uniform_expansion_free_bar_analytic` | 自由热膨胀 ux ≈ αΔT·L，应力≈0（最小刚体约束） | PASS，相对误差 <15% |
| `clamped_boundary_thermal_stress_scale` | 边界全约束热应力 O(EαΔT) | PASS |
| `equilibrium_residual_reported` | 平衡残差 <1e−6 | PASS（实测 8.5e−15 量级） |
| `plane_strain_runs` | 平面应变分支可解 | PASS |

**重要限制**：力学模块材料参数（E_solid=200 GPa、E_void=2e8 Pa、ν=0.3、α=12e−6、T_ref=300 K）均为 **DEMO / NOT OFFICIAL**。未与 COMSOL 热–结构结果对照，因此所有含应力的可行性结论仍标记 `UNVERIFIED`。在力学模块通过高保真验证前，`THERMAL_ONLY` 结果不会被标记为最终工程可行（`final_feasible=UNKNOWN`）。

## 3. 统一评价协议（`physics/evaluation.py`）

`tests/physics/test_evaluation.py`（4 项全 PASS）：

- 相同密度场无论来自 RBF/SAC 参数还是直接 MMA 场，统一评价数值完全一致（rel 1e−12）；
- 无力学求解器时 `mechanical_valid=UNKNOWN`、`final_feasible=UNKNOWN`，`max_stress=None`，绝不伪造；
- 二值化评价触发完整 PDE 重解（非复用优化阶段结果）；
- 未计算指标保持 null + UNKNOWN。

## 4. 全量测试汇总

`python -m pytest tests -q`：**41 项，40 通过，1 跳过（缺 SB3）**，0 失败。

## 5. 尚未验证

- 与 COMSOL 相同工况的温度场数值对比（需合法 COMSOL + MPh）；
- 网格无关的应力峰值收敛性（需更多网格与高保真参考）；
- 结构模态/约束充分性的独立模态分析（当前仅检查刚体模态被约束）。
