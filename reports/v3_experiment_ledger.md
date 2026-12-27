# v3 实验台账（按真实结果文件复核）

生成脚本：`scripts/build_v3_ledger.py`；数据源：reports/v3_experiment_ledger.json。

## 统计更正

旧的“九次训练覆盖 A/B/C1/C2/C3/B2”表述**不准确**。
真实情况：v3 新训练 **9 次**，只覆盖 C1 / C2 / B2 三个方法（各 3 seeds × 2000 步）；A / B / C3 是既有 v1/v2 的 3-seed 结果，作为参考**复用**，v3 未重跑。v3 分析共使用 21 份真实结果文件。

## 逐方法核对

| 分组 | 方法 | 运行数 | 种子 | 步数 | 来源目录 | 本轮性质 |
|---|---|---:|---|---|---|
| A | `sac_full` | 3 | [0, 1, 2] | [2000] | runs/official_rl_train/experiments | 既有结果复用 |
| B | `sac_pbrs_v2` | 3 | [0, 1, 2] | [2000] | runs/official_rl_train/corrected_experiments_v2 | 既有结果复用 |
| B2 | `sac_b2_v3` | 3 | [0, 1, 2] | [2000] | runs/official_rl_train/ablation_v3 | v3 新训练 |
| C1 | `sac_c1_v3` | 3 | [0, 1, 2] | [2000] | runs/official_rl_train/ablation_v3 | v3 新训练 |
| C2 | `sac_c2_v3` | 3 | [0, 1, 2] | [2000] | runs/official_rl_train/ablation_v3 | v3 新训练 |
| C3 | `sac_physics_v2` | 3 | [0, 1, 2] | [2000] | runs/official_rl_train/corrected_experiments_v2 | 既有结果复用 |
| GLOBAL | `global_search` | 1 | [0] | [2000] | runs/official_rl_train/experiments | 既有结果复用 |
| RANDOM | `random` | 1 | [0] | [2000] | runs/official_rl_train/experiments | 既有结果复用 |
| STANDARD | `sac_standard` | 1 | [0] | [2000] | runs/official_rl_train/experiments | 既有结果复用 |

所有被纳入对照的运行均为 2000 步；C1/C2/B2 的真实结果位于 `runs/official_rl_train/ablation_v3/`，v1/v2 结果目录保持原样未覆盖。
