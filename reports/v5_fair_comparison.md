# v5 公平对照：四种动作机制，同一可行起点

数据源：`runs\official_rl_train\v5_experiments_topology_fixed`、`runs\official_rl_train\v5_experiments_original_full`、`runs\official_rl_train\v5_experiments_global_short`、`runs\official_rl_train\v5_experiments`；四臂均从真实可行的 `s1_series_box` 出发，同一 0.2 mm 求解格，同一**完整 100 V 复评预算（每 run 5 次）**。全局搜索每步约 200 s，故只执行 5 个廉价提案步但每步复评；其余臂执行 400 个廉价提案步、每 100 步复评。成本列如实披露差异。

| 臂 | 运行 | 计划/实跑步数 | 100V复评 | 状态 | 可行复评率 | step>0 新可行 | 新可行最佳 band1 (W) | 相对 S1 | 温度裕量 (K) | 拒绝动作 | 总 PDE |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary local random perturbation | 3 | 400/400/400/400 | 5 | TRAINED×3 | 1.000 | 15 | 208.44 | 2.06% | 1600.3 | 0.0 | 406 |
| existing global search | 3 | 5/5/5/5 | 5 | TRAINED×3 | 0.533 | 4 | 204.18 | -0.02% | 1618.6 | 0.0 | 13 |
| original SAC action mechanism | 3 | 400/400/400/400 | 5 | TRAINED×3 | 0.133 | 2 | 204.18 | -0.02% | 1618.6 | 0.0 | 406 |
| topology-preserving SAC actions | 3 | 400/400/400/400 | 5 | TRAINED×3 | 0.200 | 3 | 204.17 | -0.03% | 1618.2 | 250.7 | 406 |

## 关键判定

- 全体 12 次运行在 step>0 之后的新可行结构数：**24**。
- 计划/实跑步数按每个结果 JSON 的 `steps_planned`/`steps_executed` 如实列出；全局搜索臂按完整物理复评预算匹配，而不是按廉价提案步数匹配。本次无提前停止。
- 起点可行性来自独立 S1 复核，不靠任何臂的 step 0 复评。旧 v5 结果的 `step_00000` 实际是**第一次动作之后**的复评；新结果显式记录 `start_before_action`。新可行结构按几何 hash 排除所有起点/基线 hash，重复复评不算发现。
- 结构化扰动的 `branch_stubs` band1=221.49 W（比 S1 高 8.45%），来自响应面，不是 RL 创新。

## 拒绝原因（动作有效性证据）

- ordinary local random perturbation：动作拒绝 无；真实 100 V 复评失败项 无
- existing global search：动作拒绝 无；真实 100 V 复评失败项 T_below_official_limit=7, steady_converged=7
- original SAC action mechanism：动作拒绝 无；真实 100 V 复评失败项 T_below_official_limit=13, coarse_guard_rankable=12, single_connectivity=12, steady_converged=13
- topology-preserving SAC actions：动作拒绝 DISCONNECTED=525, MIN_GAP=82, SHORTCUT_BRIDGE=145；真实 100 V 复评失败项 coarse_guard_rankable=12, single_connectivity=12

## 口径

- 可行 = 真实 100 V 耦合 status OK、T_max<3273.15 K、296400 格、单连通、粗化守护可排序。
- band1 = 该可行解在 h=0.2 mm、n_rays=4、far_field=4 下的 0–3 μm 净出射，仅作相对排序。
- 冷态筛选电阻、300 W 诊断温度、超温迭代温度不作为性能或可行性结论。
- 电极导热 NOT_MODELED；D8 盒包络与端点接触仍是未验证假设。
