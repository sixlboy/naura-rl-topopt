# 第八阶段交付说明

> **DEMO / NOT OFFICIAL**。

## 1. 工件清单

| 命令 | 入口 | 产物 |
|---|---|---|
| v4 物理审计 | `v4-audit` | `runs/phase8/v4_audit.json` |
| 工况族生成 | `v4-cases` | `runs/phase8/v4_cases.json` |
| 单工况拓扑优化 | `v4-caseopt` | `v4_caseopt.json` + `design_<工况>__<方法>.npy` |
| 交叉评价 | `v4-cross` | `v4_cross.json` |
| 鲁棒优化 | `v4-robust` | `v4_robust.json` + `design_robust_<mode>.npy` |
| 网格验证 | `v4-mesh` | `v4_mesh.json` |
| RL 准入 | `v4-admission` | `v4_admission.json` |
| 图表与报告 | `render-phase8` | `figures/phase8_*.png` + `reports/phase8_*.md` |

## 2. 一键复现（PowerShell）

```powershell
.\scripts\phase8_commands.ps1 -All
```

分步：
```powershell
.\scripts\phase8_commands.ps1 -Audit\n.\scripts\phase8_commands.ps1 -Cases\n.\scripts\phase8_commands.ps1 -CaseOpt\n.\scripts\phase8_commands.ps1 -Cross\n.\scripts\phase8_commands.ps1 -Robust\n.\scripts\phase8_commands.ps1 -Mesh\n.\scripts\phase8_commands.ps1 -Admission\n.\scripts\phase8_commands.ps1 -Render\n
```

## 3. 五问五答

### ① 不同热源位置是否产生显著不同的最优拓扑？

**是，但幅度有限。** 源位置族内部平均非对角 IoU 0.528，最优布局随主热源位置移动；设计重心与热源重心的相关系数见准入报告 Q2（r ≈ 0.83），说明这是一个几乎一维的规律，而不是需要策略去学的映射。

### ② 冷源切换是否改变最优导热路径？

**是，而且是本阶段最强的一次变化。** 只开左板时最优结构把热量导向左侧，只开右板则导向右侧；把 A1 的最优结构放进 C2，遗憾高达 4.184 K（比值 85 → RESOLVED）。这个失败在物理上完全可解释：主通路被接到了关闭的冷板上。

### ③ 一块固定实体能否兼顾所有工况？

**能，代价很小。** 四种聚合器给出的固定实体中，最差工况最好的一个是 5.622 K；与逐工况最优相比，最差遗憾见 `phase8_cross_case_performance.md` §4（0.806 K）。代价集中在一个特定的跨族配对上，而不是普遍存在。

### ④ 工况专用优化相对通用布局究竟有多大收益？

**专用化每工况平均只赢 0.249 K（范围 0.081–0.623 K）**，而代价是 N 块不同的板。相比之下，同一工况内换一个优化器就能造成 0.236 K 的差异——**选对优化器比选对布局更值钱**。

### ⑤ 这些任务是否真正需要强化学习？

**不需要。** 准入判定为 **RL UNNECESSARY**，SAC 未获授权（`sac_authorised = False`）。三条独立的理由：

1. 一块固定布局已经把最差遗憾压到 1 K 以内；
2. 0-PDE 规则族离最优只差 0.19 K（中位数），而经典优化要 554 次 PDE；
3. 单次求解仅 16 ms，策略推理省不下有意义的时间。

## 4. 明确没有做的事

- 没有启动任何 SAC 训练、代理模型训练或大规模参数搜索；
- 没有放宽任何物理参数来制造 RL 收益；
- 没有把 `UNVERIFIED` 的结果写成结论；
- `v4` 尚未接入任何 RL 环境（见 `phase8_rl_admission.md` Q7）。

## 5. 图索引

- `figures/01`
- `figures/02`
- `figures/03`
- `figures/04`
- `figures/05`
- `figures/06`
- `figures/07`
- `figures/08`
- `figures/09`
- `figures/10`
- `figures/11`