# 实体强化学习设计与 SAC + 离散局部优化（DEMO / NOT OFFICIAL）

## 1. 实体 RL 环境（`src/naura_topopt/rl/solid_env.py`）

保留 RBF 低维参数化，但动作不再直接以连续密度目标发奖。每个 step 的实体化流水线：

`RBF 系数动作 → 空间滤波 → Heaviside 投影 → 固定实体/空洞修正 → 体积分数修复 → 0/1 二值化 → 连通性检查 → 真实热 PDE 重解`

- 状态：设计参数 z、当前二值 RMSE/J、体积分数、热负载因子、温度标准差、目标温度偏差、约束违反、可行性、剩余步数。归一化器 `simp_normalize.py` 支持 `save_normalizer/load_normalizer`，训练中保持一致。
- 奖励：`(J_previous_binary − J_new_binary)/J_reference − 惩罚`；`J_reference` 为当前工况的固定原始结构值。惩罚区分热学、机械、几何、制造四类。
- 机械求解未执行时 `mechanical_status=UNKNOWN`，**不会自动 PASS**；硬约束违反记录原因并给负奖励/终止。
- 防刷分：重复相同动作第二次奖励 -1.01（首次 -0.82），实测已验证。
- 工况：`default_case_sets()` 冻结 train / validation / unseen 三组，名称无交集（实测 overlap=∅）。支持负载大小、热源位置、换热系数、外界温度、目标温度在物理边界内随机化，测试集不参与调优。
- `train-rl` 在 `cfg.rl.use_solid_env=true`（默认）时使用该环境；`train_log.csv` 记录 episode、timesteps、reward、binary_rmse、最佳可行目标、actor/critic loss、entropy、learning rate、replay buffer、GPU 显存、CPU、PDE 调用、速度、ETA、checkpoint 路径。

## 2. 混合系统（`src/naura_topopt/hybrid/solid_pipeline.py`）

流程：SAC 候选 → 二值实体化 → 几何检查 → 快速 PDE 筛选 → Top-K 离散局部搜索 → 热–结构统一重评 → 最优可行实体 → COMSOL（仅合法授权时）。

- 无真实 checkpoint 时 SAC 轨道返回 **UNTRAINED / BLOCKED**；独立 Random Search + 相同离散局部搜索轨道照常运行，二者分列，绝不互冒。
- 最终排名只用 post-local 的二值统一目标；无 COMSOL 验证时全结果标 **DEMO_FEM_ONLY**。
- 分阶段收益归因：候选筛选、局部搜索、统一重评三段分别记录 RMSE 与 PDE 成本。

### 实测（`runs/hybrid_20261120_205410/`，21×15，8 候选，Top-3）

| 轨道 | 状态 | 筛选 RMSE | 局部后 RMSE | 统一二值 RMSE | PDE（筛选/局部/重评） |
|---|---|---:|---:|---:|---|
| SAC | UNTRAINED / BLOCKED（无 checkpoint） | — | — | — | — |
| Random Search + 离散局部 | EVALUATED | 16.822 K | 12.521 K | 12.521 K | 4 / 89 / 6（总 99） |

几何有效候选 4/8；可行候选 0/3（DEMO 热弹性约束下低预算运行未产生同时满足几何/热/机械的设计）。因此**不能把 12.521 K 解读为已验收的实体设计**，只说明本地离散搜索在该工况下有真实改善。

## 3. 训练状态

- Python 3.12.10；RTX 5070 Ti 16 GB（驱动 591.86）。
- torch / stable-baselines3 **尚未安装**；`verify_rl_readiness.py` 实测诚实返回 BLOCKED（退出码 3）。
- 未启动正式 SAC 训练；`figures/07_sac_reward.png`、`08_sac_binary_performance.png` 为 DATA UNAVAILABLE 占位，不伪造学习曲线。
- 用户安装 GPU wheel 后按 `scripts/phase4_commands.ps1` 的 `[USER ONLY]` 段手动启动。
