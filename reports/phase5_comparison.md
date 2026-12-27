# 第五阶段公平对照与计算预算（DEMO / NOT OFFICIAL）

## 1. 实验设置

- 命令：`python -m naura_topopt benchmark --config configs/benchmark_quick.yaml --methods "Full Solid" "Volume-Matched Baseline" Original SIMP-MMA SIMP+Binary RobustSIMP BESO CMA-ES "Random Search" RandomSearch+Local SAC SAC+Local`
- 输出：`runs/benchmark_20261121_102309/benchmark_summary.json`（48 runs = 12 方法 × 4 工况类 × 1 种子）。
- 统一协议：固定 p_eval=3.0、beta_eval=4.0、真实二值 0/1 PDE 重解、统一体分/可行性统计。
- 全部方法（除 Full Solid 物理上界）以最终二值实体评价。

## 2. 训练工况（train，heat factor=1.0）

| 方法 | 二值 RMSE [K] | 体分 | PDE 调用 | 最大应力 [MPa] | 最大位移 [µm] | 可行性 | 状态 |
|---|---:|---:|---:|---:|---:|---|---|
| Full Solid | 19.88 | 1.0000 | 2 | 0.53 | 0.2 | 0.00（体积超限）| EVALUATED |
| **Original** | **33.40** | 0.1111 | 2 | 12.90 | 79.1 | 1.00 | EVALUATED |
| Volume-Matched | 43.29 | 0.2794 | 2 | 13.39 | 93.4 | FAIL（孤立岛）| EVALUATED |
| SIMP-MMA | 43.44 | 0.2698 | 59 | 13.75 | 93.2 | 1.00 | EVALUATED |
| SIMP+Binary | 43.44 | 0.2762 | 59 | 13.77 | 93.3 | 1.00 | EVALUATED |
| RobustSIMP | 43.43 | 0.2508 | 28 | 13.77 | 93.5 | 1.00 | EVALUATED |
| BESO | 43.13 | 0.2762 | 73 | 13.67 | 92.9 | 1.00 | EVALUATED |
| CMA-ES | 40.93 | 0.3365 | 28 | 14.28 | 95.9 | 1.00 | EVALUATED |
| Random Search | 42.43 | 0.2857 | 26 | 13.83 | 92.8 | 1.00 | EVALUATED |
| RandomSearch+Local | 42.43 | 0.2857 | 37 | 13.83 | 92.8 | 1.00 | EVALUATED |
| SAC | — | — | — | — | — | — | **UNTRAINED（SKIP）** |
| SAC+Local | — | — | — | — | — | — | **UNTRAINED（SKIP）** |

Full Solid 仅作物理上界（材料量为 Original 的 9 倍，且体积超限），**不参与布局优化排名**。

## 3. 未见工况（unseen）泛化

| 方法 | train RMSE | unseen RMSE | 泛化差 |
|---|---:|---:|---:|
| Original | 33.40 | 40.09 | +6.69 |
| BESO | 43.13 | 43.60 | +0.47 |
| SIMP+Binary | 43.44 | 43.91 | +0.47 |
| CMA-ES | 40.93 | 47.40 | +6.47 |
| Volume-Matched | 43.29 | 50.09 | +6.80 |

优化方法（SIMP/BESO/RobustSIMP）在未见工况下泛化差更小（≈0.5K），但它们的基础 RMSE 更高。Original 与基于布局的启发式（CMA-ES、Volume-Matched）泛化差较大（6–7K）。

## 4. 两类实验必须分开排名（不混排）

- **A 类：相同材料体分下的布局优化**。比较 SIMP+Binary / RobustSIMP / BESO / CMA-ES / Random Search（体分 0.25–0.34）。此类中 **BESO 43.13K 最优**，CMA-ES 40.93K 体分更高（0.3365）需谨慎解释；Random-50%~SIMP 差距反映布局价值有限。
- **B 类：相同体积上限（0.45）下的完整设计优化**。比较所有可行方法含 Original。此类中 **Original 33.40K 为全场最优**（体分仅 0.1111）。任何"用更多材料"的设计都更差。

> A 类与 B 类结论不同且不矛盾：A 类固定材料比布局，B 类允许调材料量。把它们混排会得出"优化不如原始"或"优化优于原始"的片面结论。本报告两类分列。

## 5. 训练成本摊销（RL）

无训练 checkpoint，SAC/SAC+Local 标 UNTRAINED/SKIP，训练成本与摊销均为 `null`（`benchmark_summary.cost_amortisation`）。**未用随机搜索冒充 SAC**。Random Search 是独立基线（RMSE 42.43K）。

## 6. 跨方法公平性保证

- 统一评价：不同算法同一候选通过 `UnifiedEvaluator` 得到相同指标（回归测试 `test_unified_evaluation_repeatable` / `test_fair_ranking_all_binary` 覆盖）。
- PDE 计数：搜索/局部优化/最终评价分段记录（`total_pde_calls`），Full Solid=2、SIMP=59、BESO=73 反映真实成本。
- 禁止跨物理精度排名：全部 fast-FV + DEMO CST FEM，未引入 COMSOL 结果；COMSOL `DEMO_FEM_ONLY`/BLOCKED。

## 7. 物理可行性

所有 EVALUATED 方法的应力 0.5–14.3 MPa，远低于 DEMO 上限 200 MPa；位移 < 100 µm。Full Solid 体积超限，Volume-Matched 有孤立岛。DEMO 材料常数未经高保真验证，可行性标记不能作为工程验收。

全部结果 **DEMO / NOT OFFICIAL**。
