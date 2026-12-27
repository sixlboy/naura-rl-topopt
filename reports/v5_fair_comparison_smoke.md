# v5 公平对照：四种动作机制，同一可行起点

数据源：`runs\official_rl_train\v5_experiments_topology_fixed`、`runs\official_rl_train\v5_experiments_original_full`、`runs\official_rl_train\v5_experiments_global_short`、`runs\official_rl_train\v5_experiments`；四臂均从真实可行的 `s1_series_box` 出发，同一 0.2 mm 求解格，同一**完整 100 V 复评预算（每 run 4 次）**。全局搜索每步约 200 s，故只执行 5 个廉价提案步但每步复评；其余臂执行 400 个廉价提案步、每 100 步复评。成本列如实披露差异。

| 臂 | 运行 | 计划/实跑步数 | 100V复评 | 状态 | 可行复评率 | step>0 新可行 | 最佳 band1 (W) | 温度裕量 (K) | 拒绝动作 | 总 PDE |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| ordinary local random perturbation | 3 | 400/400/400/400 | 5 | TRAINED×3 | 1.000 | 15 | 208.44 ± 0.05 | 1600.3 | 0.0 | 406 |
| existing global search | 3 | 3/3/3/3 | 3 | TRAINED×3 | 0.667 | 4 | 204.18 ± 0.00 | 1618.6 | 0.0 | 6 |
| original SAC action mechanism | 2 | 400/400/400 | 5 | TRAINED×2 | 0.100 | 1 | 204.18 ± 0.00 | 1618.6 | 0.0 | 406 |
| topology-preserving SAC actions | 3 | 400/207/207/214 | 3 | AUTO_STOPPED×3 | 0.333 | 3 | 204.18 ± 0.00 | 1617.9 | 120.3 | 213 |

## 关键判定

- 全体 11 次运行在 step>0 之后的新可行结构数：**23**。
- 计划/实跑步数按每个结果 JSON 的 `steps_planned`/`steps_executed` 如实列出；全局搜索臂按完整物理复评预算匹配，而不是按廉价提案步数匹配。提前停止：sac_topology: {'ANOMALY_ALL_ACTIONS_REPEAT_OR_INVALID': 3}。这些运行未跑满计划步数，不能把更低成本解释为更高效率。
- 起点可行性来自独立 S1 复核，不靠任何臂的 step 0 复评。旧 v5 结果的 `step_00000` 实际是**第一次动作之后**的复评；新结果显式记录 `start_before_action`。新可行结构按几何 hash 排除所有起点/基线 hash，重复复评不算发现。
- 结构化扰动的 `branch_stubs` band1=221.49 W（比 S1 高 8.45%），来自响应面，不是 RL 创新。

## 拒绝原因（动作有效性证据）

- ordinary local random perturbation：动作拒绝 无；真实 100 V 复评失败项 无
- existing global search：动作拒绝 无；真实 100 V 复评失败项 T_below_official_limit=3, steady_converged=3
- original SAC action mechanism：动作拒绝 无；真实 100 V 复评失败项 T_below_official_limit=9, coarse_guard_rankable=8, single_connectivity=8, steady_converged=9
- topology-preserving SAC actions：动作拒绝 DISCONNECTED=1, NO_CANDIDATE=360；真实 100 V 复评失败项 T_below_official_limit=6, coarse_guard_rankable=4, single_connectivity=4, steady_converged=6

## 口径

- 可行 = 真实 100 V 耦合 status OK、T_max<3273.15 K、296400 格、单连通、粗化守护可排序。
- band1 = 该可行解在 h=0.2 mm、n_rays=4、far_field=4 下的 0–3 μm 净出射，仅作相对排序。
- 冷态筛选电阻、300 W 诊断温度、超温迭代温度不作为性能或可行性结论。
- 电极导热 NOT_MODELED；D8 盒包络与端点接触仍是未验证假设。
