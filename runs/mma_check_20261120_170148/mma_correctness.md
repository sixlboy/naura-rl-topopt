# MMA 正确性检查报告（DEMO / NOT OFFICIAL）

## 1. 算法身份判定

- 当前实现：`CCSA one-sided, fixed-asymptote, fixed-move variant of Svanberg MMA (upper rational term only; no lower-asymptote term; L/U band does not adapt from x_k - x_{k-1})`
- 是否标准 MMA：**False**
- 独立参考实现：`two-sided adaptive MMA (Svanberg 1995/2002, alpha=beta fixed)`

| 维度 | 当前 MMA | 标准 MMA（参考） |
|---|---|---|
| 近似项 | 仅上渐近线 `p/(U-x)` + 线性 `c·x` | 双侧 `p/(U-x)+q/(x-L)` |
| 渐近线 | 固定 band `asymptote·(xmax-xmin)` | 依 `x_k-x_{k-1}` 自适应 L/U |
| 移动限制 | 固定 `move` 比例 | 固定 alpha=beta（同比例，语义一致） |
| 对偶求解 | 单约束 lam 二分 + 解析 xi | 单约束 lam 二分 + 解析 xi |

判定依据：`topology/mma.py::_asymptotes/_coeffs` 与 `topology/mma_verification.py::ReferenceMMA` 的逐项对照。

## 2. 子问题一阶一致性（展开点梯度 = 解析梯度）

| 实现 | 最大绝对误差 | 相对误差 | 数值匹配 f(x_k) 误差 | 通过 |
|---|---:|---:|---:|:---:|
| current | 3.023e-10 | 2.318e-10 | 0.000e+00 | PASS |
| reference | 1.467e-10 | 1.125e-10 | 4.441e-16 | PASS |

## 3. 独立基准（全部以最终 x 统一重算）

| 问题 | 方法 | 最终目标 | 约束违反 |
|---|---|---:|---:|
| quadratic_1d_active | current | 0.005000 | 0.000e+00 |
| quadratic_1d_active | reference | 0.005000 | 0.000e+00 |
| quadratic_1d_active | slsqp | 0.005000 | 0.000e+00 |
| convex_qp_6d | current | 0.247169 | 0.000e+00 |
| convex_qp_6d | reference | 0.044363 | 0.000e+00 |
| convex_qp_6d | slsqp | 0.033025 | 0.000e+00 |
| rosenbrock_4d | current | 13.119375 | 0.000e+00 |
| rosenbrock_4d | reference | 2.552740 | 0.000e+00 |
| rosenbrock_4d | slsqp | 0.528182 | 0.000e+00 |

- 所有解在盒内：`True`
- 所有最终约束满足：`True`
- 全部梯度检查通过：`True`

## 4. 结论

The shipped MMA is a valid conservative separable-convex CCSA variant (first-order consistent, box-constrained and constraint-satisfying on independent benchmarks), but it is NOT textbook two-sided adaptive MMA. Label it accurately as a variant; ReferenceMMA is provided as an independent oracle, not as a production replacement.

现有 `tests/unit/test_mma.py` 回归测试保持原样并通过。本核验模块不改变任何生产代码行为。
