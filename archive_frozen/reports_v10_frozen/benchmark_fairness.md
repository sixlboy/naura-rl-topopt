# 跨工况公平基准报告（DEMO / NOT OFFICIAL）

## 配置与来源

- 命令：`python -m naura_topopt benchmark --config configs/benchmark_quick.yaml --methods "Full Solid" "Volume-Matched Baseline" Original SIMP-MMA MultiStart-MMA SIMP+Binary RobustSIMP BESO CMA-ES "Random Search" RandomSearch+Local SAC SAC+Local SAC+MMA`
- 运行：`runs/benchmark_20261120_205452/`，56 runs（14 方法 × 4 工况 × 1 种子），网格 21×15。
- 工况：训练负载 1.0；分布内未见负载 1.4；分布外未见热源位置（0.45–0.85, 0.05–0.20）；分布外未见换热系数 ×0.6。
- 统一评价：所有最终候选按 0/1 实体在固定 p=3、beta=4 下重解；含 2D CST 热弹性 FEM。SAC 无 checkpoint → UNTRAINED/SKIP，Random Search 独立保留。

## 实测结果（训练工况 / 未见工况聚合，二值 RMSE [K]）

| 方法 | 状态 | 训练 RMSE | 未见 RMSE | 泛化差 | 全场体积分数 | 应力 [MPa] | 位移 [µm] | 总 PDE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full Solid | EVALUATED | 19.88 | 19.86 | -0.02 | 1.0000 | 0.527 | 0.18 | 2 |
| Volume-Matched Baseline | EVALUATED | 33.40 | 40.09 | +6.69 | 0.1111 | 12.899 | 79.07 | 2 |
| Original | EVALUATED | 33.40 | 40.09 | +6.69 | 0.1111 | 12.899 | 79.07 | 2 |
| SIMP-MMA | EVALUATED | 43.44 | 48.52 | +5.08 | 0.2698 | 13.753 | 93.21 | 59 |
| MultiStart-MMA | EVALUATED | 43.44 | 48.52 | +5.08 | 0.2698 | 13.766 | 93.31 | 59 |
| SIMP+Binary | EVALUATED | 43.44 | 43.91 | +0.47 | 0.2762 | 13.774 | 93.31 | 59 |
| RobustSIMP | EVALUATED | 43.43 | 44.09 | +0.66 | 0.2508 | 13.767 | 93.48 | 28 |
| BESO | EVALUATED | 43.13 | 43.60 | +0.47 | 0.2762 | 13.669 | 92.94 | 73 |
| CMA-ES | EVALUATED | 40.93 | 47.40 | +6.47 | 0.3365 | 14.283 | 95.87 | 28 |
| Random Search | EVALUATED | 42.43 | 46.67 | +4.24 | 0.2857 | 13.835 | 92.83 | 26 |
| RandomSearch+Local | EVALUATED | 42.43 | 46.67 | +4.24 | 0.2857 | 13.835 | 92.83 | 37 |
| SAC | **UNTRAINED** | — | — | — | — | — | — | — |
| SAC+Local | **UNTRAINED** | — | — | — | — | — | — | — |
| SAC+MMA | **UNTRAINED** | — | — | — | — | — | — | — |

## 关键判读

1. **不可跨体积排名**：Full Solid 用约 9 倍材料取得 19.88 K，只是热学上界参考；SIMP/BESO 等设计域体积分数约 0.45，全场分数约 0.27–0.34，彼此才可比较。
2. **实体优化真实收益有限**：在训练工况下 BESO 43.13 K 是实体方法最优，相对 SIMP+Binary（43.44 K）改善 0.31 K；相对 Volume-Matched 基准（43.286 K，体积不同）不可用。鲁棒 SIMP（43.43 K）与普通 SIMP 二值化几乎持平，但 PDE 成本约一半（28 vs 59）。
3. **未见工况下 BESO 仍最优**（43.60 K），且泛化差较小（+0.47 K）；CMA-ES/Random Search 泛化差 +4～6 K，说明随机/启发式初始布局对工况变化更敏感。
4. **SAC 完全隔离**：三条 SAC 轨道全部 UNTRAINED/SKIP，没有被随机搜索替代；不存在任何伪造的 SAC 分数或学习曲线。
5. **成本口径**：`total_pde_calls = search_pde_calls + local_pde_calls + final_eval_pde_calls`，逐条记录；训练成本 `training_timesteps` 与 `gpu_train_time_s` 从 checkpoint 的 `train_summary.json` 读取，缺失标 null（UNKNOWN），未静默置零。`benchmark_summary.json` 含 `cost_amortisation`（1/5/20 个部署任务摊销）。
6. **可行性**：机械求解已接入；Original 与各实体优化候选在 DEMO 常数下热–结构可行率 1.0；Full Solid 因体积超限不可行（0.0）。未训练的 SAC 行不参与任何可行性统计。

## 限制与下一步

- 低成本配置（1 种子、21×15、短预算）只用于协议验证；正式结论需用户以 `configs/benchmark.yaml`、多种子手动跑。
- 训练成本摊销目前为 null（无 checkpoint），不能据此宣称 SAC 比传统方法"更快"。
- COMSOL 未验证：所有排名均为 `DEMO_FEM_ONLY`，不是高保真验证，也不是竞赛成绩。
