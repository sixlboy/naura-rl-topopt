# 第三阶段交付报告：实体拓扑质量优化与真实 RL 训练准备

- 日期：2026-11-20
- 范围：`.`（未重建、未移动项目）
- 标记：所有数据 `DEMO / NOT OFFICIAL`；官方几何/材料/评分未提供；COMSOL 授权 UNVERIFIED、接口 BLOCKED
- 约束遵守：**未启动正式 SAC 训练、未生成大规模数据、未运行昂贵 COMSOL 仿真、未绕网络/许可证**

## 任务一：优化二值结构（DONE）

模块 `src/naura_topopt/topology/binary_study.py` + CLI `binary-study`，全部真实 PDE 重解：

1. **中间密度**：核心灰区比例 10.1%（108/1073），宽频带 16.1%；距热源近/中/远分层 0.101/0.101/0.097，行/列剖面见 JSON。
2. **Heaviside beta 敏感性**：beta=1/2/4/8/16 逐一短 MMA + 二值重解，RMSE 53.999–54.033 K；灰区比例随 beta 从 0.153 降到 0.021。
3. **阈值敏感性**：0.35/0.45/0.5/0.55/0.65 + 体积保持阈值 0.446；体积保持消除固定 η=0.5 造成的 -0.0168 全场体积分数漂移。
4. **惩罚延续策略**：固定 p3β4、级联 123/124、1.5-2.5-3/248、延迟投影 123/118，二值 RMSE 53.926–54.040 K。
5. **二值修复**：体积保持邻域投票（2 对翻转）+ 连通性检查（0 孤岛）+ 二值域成对交换（48 试）+ 短 MMA 重启；材料预算严格守恒（183→183 节点）。
6. **四设计对比（真实热 + DEMO 应力重解）**：
   | 设计 | 连续/二值 RMSE [K] | 最大应力 [MPa] | 全场体积 | 可行性 |
   |---|---|---:|---:|---|
   | Original | 55.181 / 54.699 | 6.074 | 0.1092 | PASS |
   | Continuous | 31.345 / 54.141 | 6.055 | 0.1671 | PASS |
   | Binary | 54.159 / 54.159 | 6.054 | 0.1823 | PASS |
   | Repaired | 54.095 / 54.095 | 6.081 | 0.1775 | PASS |
7. **损失归因**：连续→二值 +22.814 K；固定 η 阈值体积漂移 -0.0168；应力 +51.6%；SIMP `k=rho^p` 灰区弱桥接被硬阈值删除。**连续密度 RMSE 不作为最终收益。** 详见 `reports/binary_structure_loss.md`、三张 PNG 曲线。

## 任务二：核验 MMA（DONE）

`src/naura_topopt/topology/mma_verification.py` + CLI `mma-check`：

- **身份判定**：当前实现 = 单侧固定渐近线 CCSA 变体，**非标准 MMA**（仅上渐近线 `p/(U-x)`+`c·x`，无 `q/(x-L)`；L/U 为固定 band 不随 `x_k-x_{k-1}` 自适应；移动比例固定）。已在 `mma.py` 加 `variant` 标注。
- **梯度检查**：子问题在展开点的 d/dx 与解析梯度一致，最大相对误差 current 2.3e-10、reference 1.1e-9。
- **独立基准**：1D 二次（两 MMA 与 SLSQP 均 0.005）、6D 凸 QP、4D Rosenbrock，全部在盒内、约束违反=0。
- **参考 oracle**：独立双侧自适应 MMA，仅验证用，不接入生产；原 `test_mma.py` 回归保持。详见 `reports/mma_correctness.md`。

## 任务三：PyTorch 环境准备（ENV PENDING，脚本 DONE）

- **实测**：Python 3.12.10、RTX 5070 Ti 16GB/驱动 591.86、torch/SB3 未安装（`find_spec=None`）。
- **方案**：`docs/RL_SETUP.md` 含 cu128 GPU wheel、CPU 回退、离线 wheelhouse + 哈希校验；**单次限时安装 `--timeout 60 --retries 2`，失败即停，不无限重试**。
- **readiness 脚本**（装好后用户手动跑）覆盖：CUDA 可用性（不可用标 PARTIAL，不伪装 GPU PASS）、GPU 上 SAC 策略前向（校验参数 device）、Gymnasium check_env、checkpoint 存读、loss 曲线 CSV/PNG + TensorBoard events。
- **无 torch 实测**：`BLOCKED` 退出码 3 + 结构化报告，未伪造；`test_rl_readiness.py` 5 PASS + 1 SKIP。详见 `reports/rl_readiness.md`。

## 任务四：真实 SAC 与基准隔离（DONE）

`src/naura_topopt/benchmark/runner.py`：

- 无 checkpoint → SAC / SAC+MMA 标 `UNTRAINED` + SKIP，绝不以随机搜索替代后仍挂 SAC 标签。
- **Random Search 独立成基线**；hybrid 随机候选加 `origin` 字段，不冒充 trained-SAC。
- 统一 `UnifiedEvaluator` 评价协议（固定 p_eval/beta_eval，二值真实重解）不变；增加成本字段 `total_pde_calls`（含搜索+MMA局部+最终重解）、`mma_iterations`、`training_timesteps`（取自 checkpoint train_summary，未知标 null）。
- 训练工况 1.0 与未见 0.7/1.4 的评价与泛化差距保留。
- 实测 quick 基准 14 runs：SAC/SAC+MMA 各 2 工况全 UNTRAINED；Random Search 独立 EVALUATED。新增 4 项完整性测试全过。

## 任务五：交付物清单

| 交付物 | 路径 |
|---|---|
| 二值损失分析报告 | `reports/binary_structure_loss.md` |
| 投影/阈值敏感性曲线 | `runs/binary_study_*/projection_sensitivity.png`, `threshold_sensitivity.png`, `design_maps.png` |
| MMA 正确性报告 | `reports/mma_correctness.md` |
| SAC 训练准备检查 | `reports/rl_readiness.md` |
| 完整 PowerShell 命令 | `scripts/phase3_commands.ps1` |
| 下一阶段训练配置 | `configs/sac_real_train.yaml` |
| 文档维护 | `README.md`, `AGENTS.md`, `PROJECT_STATUS.md` |
| 新增 CLI | `binary-study`, `mma-check`（共 14 命令） |

**测试**：pytest 51 PASS + 1 SKIP（缺 SB3）、validate 11/11、compileall OK、14 命令 --help 全过。
