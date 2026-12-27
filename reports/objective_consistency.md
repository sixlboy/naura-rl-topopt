# 优化目标一致性报告（11 K vs 43 K 差异调查）

- 日期：2026-11-20
- 状态：**DONE**（根因定位 + 修复 + 回归测试）

## 1. 现象

历史运行日志中：

- `optimize` 内部输出 `best J≈8.2–8.6 K`；
- `benchmark` 对最终设计重评 `temperature_rmse≈43 K`；
- 差异约 5 倍，导致跨方法排名不可信。

实际读取 `runs/optimize_20261120_151830/history.json` 得到直接证据：

| 迭代 | p（惩罚） | beta | 内部 J / RMSE (K) |
|---|---|---|---|
| 0 | 1.0 | 1.0 | 8.597 |
| 1 | 1.0 | 1.0 | 8.552 |
| 2 | 2.0 | 2.0 | 10.291 |
| 4 | 3.0 | 4.0 | 31.363 |
| 5 | 3.0 | 4.0 | 31.297 |

`benchmark` 用 `cfg.simp.p_k=3.0` 重评同一类设计得 ~43 K。

## 2. 逐项排查结论

| 检查项 | 结论 |
|---|---|
| 1. SIMP 惩罚延续 | **根因**：内部 J 在 p=1/2/3 不同阶段计算，数值不可比；`best_x` 取了 p=1 的最小值 8.55 K |
| 2. 热导率插值 | `k = k_v + (k_s−k_v)ρ^p`，`physics/heat.py::conductivity`，正确；p 越大中间密度导热越差 → 温度越高，解释 8→31 K 上升 |
| 3. 密度滤波 / Heaviside 投影 | `topology/simp.py`，质量守恒与链式求导经 FD 检查通过；非差异来源 |
| 4. 目标 vs RMSE 定义 | `objective(rmse)` 与 `metrics` 的 RMSE 公式一致（同一表达式）；非定义差异，是 p 不同 |
| 5. 最终评价材料参数 | 都用 `k_solid=180, k_void=0.2`；一致 |
| 6. 设计域 vs 评价域 | 设计域 `design_window`、评价域 `eval_window` 独立；一致，非差异来源 |

**根因确定**：唯一来源是**跨延续阶段用不可比的目标值选择 best**，并把该值当作最终性能报告；而基准重评固定在 `p=3`。此外 `final_density` 保存的是最后一次迭代的设计，不是 `best_x`，进一步加剧不一致。

## 3. 修复

1. 新增 `physics/evaluation.py::UnifiedEvaluator`：固定 `p_eval=p_k=3`、`beta_eval=projection_beta=4`、评价域 `eval_surface`。
2. 优化器 `best_x` 现在用 `unified_obj()`（固定 p/beta 的真实 PDE 求解）选择，并把每个迭代的 `unified_objective` 写入 history。
3. `final_density` 改为 `best_x` 对应的投影物理场。
4. 每个最终候选同时输出：
   - `best_objective`（统一固定参数）；
   - `unified_continuous`（连续场统一评价，真实重解）；
   - `unified_binary`（二值实体统一评价，真实重解）；
   - `volume_fraction`；
   - `final_feasible`（thermal/mechanical/manufacturing 三状态合成）。
5. 基准、混合优化排行榜全部改用统一评价，禁止跨阶段/跨精度比较。

## 4. 验证（实测）

运行 `python -m naura_topopt optimize --config configs/simp_mma.yaml --max-evals 12`：

```
[SIMP+MMA] unified J=31.2049K continuous_rmse=31.205K binary_rmse=53.947K
```

`runs/optimize_*/summary.json`：

- `best_objective = 31.2049`
- `unified_continuous.temperature_rmse = 31.2049`（**完全一致**）
- `unified_binary.temperature_rmse = 53.9468`（独立重算，更差，符合 SIMP 中间密度优势的预期）
- `p_eval = 3.0`（固定）

回归测试 `tests/integration/test_objective_consistency.py`（3 项）全部通过，锁定：
- best 目标 == 统一重评目标；
- best 来自统一 trace 最小值，非延续阶段 raw J 最小值；
- final_density == best_x 的投影场；
- 力学未接入时 `final_feasible=UNKNOWN`，绝不 PASS。

## 5. 结论

11 K vs 43 K 差异已消除；所有最终候选现在有四元组记录（优化目标 / 连续场统一评价 / 二值场统一评价 / 体积分数 + 约束状态），且排名只使用统一评价。状态 **DONE**。
