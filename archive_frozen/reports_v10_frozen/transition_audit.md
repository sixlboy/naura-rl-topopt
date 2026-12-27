# 动作空间与训练数据一致性审计（任务 §8）

> 生成：2026-11-25 14:59:08　数据源：真实 `telemetry.jsonl`　schema：`official_rl.transition_audit/1`

本报告由 `scripts/build_transition_audit_report.py` 直接调用真实审计代码生成；所有数值均为实测，缺失字段如实显示为低覆盖率，**不伪造**。

## 1. 逐次转移必备字段覆盖率

每次经验转移必须保存：`state_before`、`raw_action`、`executed_action`、`candidate_geometry_hash`、`actual_next_state`、`accepted`、`reward_components`、`physics_status`、`fidelity`、`terminated`、`truncated`。

| 运行 | 转移数 | state_before | raw_action | executed_action | candidate_geometry_hash | actual_next_state | accepted | reward_components | physics_status | fidelity | terminated | truncated | 全字段齐备 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `sac_physics_s0_2000` | 2000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | ✅ |
| `sac_pbrs_s0_2000` | 2000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | ✅ |

## 2. 动作空间映射与有效动作统计

| 运行 | 不同原始动作 | 不同几何 hash | 动作→几何比 | 合法动作率 | 接受率 | 投影改动比例 | 短路标志率 | 原始动作↔R 相关性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sac_physics_s0_2000` | 2000 | 1438 | 0.7190 | 0.7185 | 0.9990 | — | 0.0000 | 0.0234 |
| `sac_pbrs_s0_2000` | 2000 | 1457 | 0.7285 | 0.7280 | 0.9990 | — | 0.0000 | 0.0379 |

## 3. 实际改动体素数

| 运行 | 平均改动体素 | 最大改动体素 |
|---|---:|---:|
| `sac_physics_s0_2000` | 48992.4300 | 401088 |
| `sac_pbrs_s0_2000` | 13887.0700 | 410454 |

> 语义说明：cells_moved is the SYMMETRIC DIFFERENCE of the projected mask and the current mask, i.e. voxels whose occupancy flipped (added + removed). It can therefore exceed the 296400 design cells while the FILLED cell count stays exactly 296400 (discrete_equal_volume PASS on every step).

## 4. 电极与体积等硬约束（真实逐步状态）

**`sac_physics_s0_2000`**

| 约束闸 | 状态计数 |
|---|---|
| `cad_volume_analytic_equality` | UNVERIFIED × 2000 |
| `connectivity` | PASS × 2000 |
| `discrete_equal_volume` | PASS × 2000 |
| `electrode` | PASS × 2000 |
| `geometry_valid` | PASS × 2000 |
| `minimum_manufacturing_scale` | PASS × 2000 |
| `steady_temperature` | UNVERIFIED × 2000 |
| `transient_temperature` | UNVERIFIED × 2000 |

**`sac_pbrs_s0_2000`**

| 约束闸 | 状态计数 |
|---|---|
| `cad_volume_analytic_equality` | UNVERIFIED × 2000 |
| `connectivity` | PASS × 2000 |
| `discrete_equal_volume` | PASS × 2000 |
| `electrode` | PASS × 2000 |
| `geometry_valid` | PASS × 2000 |
| `minimum_manufacturing_scale` | PASS × 2000 |
| `steady_temperature` | UNVERIFIED × 2000 |
| `transient_temperature` | UNVERIFIED × 2000 |

## 5. 审计结论

- `sac_physics_s0_2000`：必备字段齐备；动作→几何比 0.7190；合法动作率 0.7185；原始 Actor 输出与真实物理改善的相关系数 0.0234（该值接近 0 表示 Actor 的**原始连续输出**与真实电阻改善几乎无线性关系，改进主要来自动作投影与几何选择，而非原始动作幅值——这是 §8 要求如实记录的结论）。
- `sac_pbrs_s0_2000`：必备字段齐备；动作→几何比 0.7285；合法动作率 0.7280；原始 Actor 输出与真实物理改善的相关系数 0.0379（该值接近 0 表示 Actor 的**原始连续输出**与真实电阻改善几乎无线性关系，改进主要来自动作投影与几何选择，而非原始动作幅值——这是 §8 要求如实记录的结论）。

## 6. 诚信声明

- 本审计只读取真实 `telemetry.jsonl`，不修改任何训练数据。
- 旧 20k 运行的遥测为稀疏格式，字段覆盖率低，已如实报告，未补写任何字段。
- 动画帧、哈希与本审计的口径一致，未为满足三维动画格式而改动训练数据。
- 动作被拒绝时，下一状态对应环境实际保留的结构；候选的物理标签仍属候选自身。
