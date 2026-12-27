# 主动搜索与分层强化学习的第一轮配对试验

两种方法各跑三个种子，从同一参考结构 240.92 W 出发。每臂各有 4 次 100 V 稳态耦合复评（含起点），每次新复评前最多走 3 步，每步用同一规则尝试 48 个候选。两种方法使用同一选型阈值 0.50 和 0–3 µm 净出射排序。

主动搜索用已复评样本更新出射与退蚀风险的岭回归模型，并用冷态电阻及候选不确定度辅助选点。分层 RL 先在可用的动作族与规模组合中选择，再选具体几何，使用整段轨迹末端的真实物理复评更新两层策略。两组均只在通过等体积、六邻域连通、固定电极及粗化拓扑守卫的候选中选择。

| 种子 | 主动搜索净出射 W | 分层 RL 净出射 W | RL 减主动 W | 风险 主动 / RL | 新通过复评 主动 / RL | 主动 / RL 形貌 |
|---|---:|---:|---:|---:|---:|---|
| 0 | 303.21 | 302.91 | -0.29 | 0.05936 / 0.02606 | 1 / 2 | [主动](<./runs/official_rl_train/topology_policy_pilot_active_search_s0/final_shape.png>) / [RL](<./runs/official_rl_train/topology_policy_pilot_hierarchical_rl_s0/final_shape.png>) |
| 1 | 349.32 | 313.47 | -35.84 | 0.4217 / 0.07415 | 2 / 3 | [主动](<./runs/official_rl_train/topology_policy_pilot_active_search_s1/final_shape.png>) / [RL](<./runs/official_rl_train/topology_policy_pilot_hierarchical_rl_s1/final_shape.png>) |
| 2 | 291.52 | 300.27 | +8.75 | 0.01723 / 0.02302 | 1 / 3 | [主动](<./runs/official_rl_train/topology_policy_pilot_active_search_s2/final_shape.png>) / [RL](<./runs/official_rl_train/topology_policy_pilot_hierarchical_rl_s2/final_shape.png>) |

附加对照用同一批已求解的候选重排。0.05 与 0.20 是事后筛查切片，训练预算仍为 0.50。

| 风险上限 | 种子 | 主动搜索净出射 W | 分层 RL 净出射 W |
|---:|---:|---:|---:|
| 0.05 | 0 | 240.92 | 302.91 |
| 0.05 | 1 | 279.87 | 281.79 |
| 0.05 | 2 | 291.52 | 300.27 |
| 0.20 | 0 | 303.21 | 302.91 |
| 0.20 | 1 | 279.87 | 313.47 |
| 0.20 | 2 | 291.52 | 300.27 |

等温电场求解次数随各方法实际遇到的合法候选数变化，配对数据记录了该成本和总耗时。本轮只有一个起点、一个风险预算，每个 RL 种子仅作三次轨迹更新。结果属于稳态工程筛查，实际冷启动、正式寿命与正式奖励仍未验证。

[配对台账](<./runs/official_rl_train/topology_policy_pilot/comparison.json>) · [实验配置](<./configs/topology_policy_comparison.yaml>)。
