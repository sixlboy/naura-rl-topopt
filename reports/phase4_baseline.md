# 第四阶段基准：严格实体评价（DEMO / NOT OFFICIAL）

## 配置与来源

- 配置：`configs/benchmark_quick.yaml`（SHA256 `edbe8ec4…c4bd4`），几何 21×15，p_eval=3.0，beta_eval=4.0，体积上限 0.45。
- 命令：`python -m naura_topopt baseline --config configs/benchmark_quick.yaml`
- 运行目录：`runs/baseline_20261120_205504/`；报告 `baseline_report.json`。
- 物理：快速有限体积热求解 + 2D CST 热弹性 FEM（DEMO 材料常数，未经 COMSOL/官方验证）。

## 实测结果（真实 0/1 二次求解）

| 设计 | 全场体积分数 | 温度 RMSE [K] | 最大应力 [MPa] | 最大位移 [µm] | 可行性 | 不可行原因 |
|---|---:|---:|---:|---:|---|---|
| Full Solid | 0.9873 | 19.872 | 0.569 | 0.19 | FAIL | 体积超限（参考上界，不是优化候选） |
| Volume-Matched Baseline | 0.2794 | 43.286 | 13.387 | 93.36 | FAIL | 2 个孤立/低于最小尺度的组件 |
| Original | 0.1111 | 33.403 | 12.899 | 79.07 | PASS | — |

每个设计记录了 `continuous_objective`、`binary_objective`、`volume_fraction`、`stress_max`、`displacement_max`、`feasibility_status`、`pde_calls=2`、`wall_time_seconds`、`physics_backend=fast_fv_python`。

## 结论与限制

1. Full Solid 仅作热学上界参考：其材料量约为 Original 的 8.9 倍，**不能**解读为布局优化收益。
2. Volume-Matched Baseline 与 Original 的设计域材料用量一致（目标体积分数 0.45），但全场体积分数不同（0.2794 vs 0.1111），因为 Original 仅填充设计域内的规则区域。二者的 RMSE 差异（43.286 vs 33.403）说明**材料放置位置**比"随机均匀撒材料"重要，但二者仍不可跨体积直接排名。
3. 热弹性 FEM 使用 DEMO 材料参数；应力/位移仅用于同一网格内的相对比较，标记为 DEMO，不能作为竞赛或工程验收数据。
4. 网格敏感性趋势与热量收支由 `python -m naura_topopt validate`（11/11 PASS）覆盖；COMSOL 高保真仍 BLOCKED（授权 UNVERIFIED）。

## 下一步

- 用户取得官方几何/材料/评分后，用 `configs/official_template.yaml` 重算同一基准。
- 取得合法 COMSOL 授权后运行 `python -m naura_topopt verify`，将 `DEMO_FEM_ONLY` 升级为 `COMSOL VERIFIED`。
