# Phase 9s3 — 0.1 mm 设计格、三维高电阻表达与三级电学筛选

> 全部数字由真实求解/真实搜索产物重算；`SCREEN_ONLY` 永远不是官方可行判定。
> 本轮未启动 SAC 正式训练、未调用 COMSOL、未做大规模搜索。

## 1. 四种分辨率与体积口径（不得混用）

| 角色 | 网格 | 用途 | 状态 |
|---|---|---|---|
| 设计格 | 0.1 mm | 候选生成、等体积/连通/电极/间隙/线宽验证 | 所有候选首先在此生成 |
| 粗物理格 | 0.5 mm | 快速等温电场筛选 | 仅在拓扑守卫通过时可用 |
| 中等验证格 | 0.2 mm | 解析间隙的电阻与电流密度复核 | 真实 PDE，仍为 SCREEN_ONLY |
| 高精度验证格 | 0.1 mm | 最终物理精度目标 | 直接 LU 全坯求解 >300 s，标 `BLOCKED_COST` |

- 解析圆柱 **294.524 mm³**；0.1 mm 光栅离散 **296.400 mm³** (296400 格，官方等式口径)；0.5 mm 粗格 **300.000 mm³** (2400 格)。解析与离散相差 -0.633%，分别记录，不互相替代。
- 设计体积换算到 0.5 mm 格是 2371.20 格，整数可表示性 = False。因此粗格等体积匹配不能冒充官方等体积。
- 非物理接触守卫：比较每个粗格界面两侧真实设计体素的面对面接触数；粗格声称导通但设计格无接触的界面记为 `phantom_edges`。理想串联基准的粗格结果为 **OK**；守卫按实测拓扑（而非假设）决定粗格电阻能否排序，任何 `phantom_edges` 或连通块变化都会触发 VETO。

## 2. 理想串联路径诊断（非 RL 结果、非官方可行）

- 规则串联基准：测地长度 297.0 设计格 (迂曲度 1.9932885906040267)，最小截面 225 格，隔离间隙 4.0 格；连通=True，电极=True。
- 0.2 mm 真实等温 PDE 电阻 0.0006913696813928771 Ω，相对实心坯料 **16.683631307742086×**；该结构体积不等于官方体积，且不是动作空间生成，只用于检查求解器与表达能力的下限。

## 3. 六种继承全局动作的实测表达力

| 动作 | 搬移比例 | 迂曲度 | 最小截面(格) | 0.2 mm R(Ω) | 相对初值 |
|---|---:|---:|---:|---:|---:|
| region_redistribute | 4.71% | 1.0 | 1300 | 4.458e-05 | 1.08× |
| path_extend | 3.04% | 1.0 | 1475 | 4.236e-05 | 1.02× |
| curve_reroute | 0.08% | 1.0 | 1950 | 3.987e-05 | 0.96× |
| cross_section_change | 0.12% | 1.0 | 1925 | 4.001e-05 | 0.97× |
| multiscale_update | — | — | — | — | ILLEGAL_ON_REVALIDATION |
| implicit_field_update | — | — | — | — | NO_LEGAL_PROPOSAL |

- 几何独立性：4/6 个不同 hash；所有合法动作的迂曲度≈1.0，电阻增益 ≤ 1.1×。**结论：六种继承动作能搬动材料，但不能形成长细串联路径。**

## 4. 连续动作接口（未训练）

- `rbf`：维度 16，3/3 个实体化成功，3 个不同几何 hash，2 个需要约束修复，2 个被守卫标出潜在旁路，R 上升 3 / 下降 0，平均 0.2 mm PDE 1.87 s。
- `local`：维度 36，3/3 个实体化成功，3 个不同几何 hash，2 个需要约束修复，2 个被守卫标出潜在旁路，R 上升 3 / 下降 0，平均 0.2 mm PDE 1.71 s。
- `neural`：维度 8，1/3 个实体化成功，1 个不同几何 hash，0 个需要约束修复，0 个被守卫标出潜在旁路，R 上升 1 / 下降 0，平均 0.2 mm PDE 2.61 s。

不同动作产生相同 hash 是阈值投影的真实结果，按原样报告；每次桥接/岛屿合并修复与几何 hash 均写入 `runs/search3d_s3/action_space_probe.json`。

## 5. 三级筛选与短规模真实搜索

| 级别 | 内容 | 是否可升格为官方 |
|---|---|---|
| L1 | 0.1 mm 格等体积/电极固定/六邻域连通/最小间隙/最小线宽 | 否（仅几何门槛） |
| L2 | 拓扑守卫后的 0.5 mm 快速 PDE + 0.2 mm 间隙可解析复核 | 否（`SCREEN_ONLY`） |
| L3 | 入选候选的真实 100 V 电热耦合复评 + 300 W 诊断 | 仅当全部门槛通过；辐射/寿命仍 UNVERIFIED |

- 搜索：7 步，2 接受 / 5 拒绝，25 次 PDE，累计 99.6 s；粗格拓扑否决 1 次，新旁路 0 次。
- 最佳筛选结构 R = 0.0028041445275291477 Ω （0.2 mm 真实 PDE，`SCREEN_ONLY`）；官方可行最佳 = **None**。
  - 步 0: `reservoir_constriction`，R=0.0004342 Ω，L3=OVER_TEMPERATURE，总体=INFEASIBLE，accepted: legal design-lattice action, better guarded SCREEN_ONLY R, real 100 V re-solve conducted。
  - 步 1: `continuous_field:rbf`，R=4.408e-05 Ω，L3=None，总体=None，rejected: worse SCREEN_ONLY design-lattice R。
  - 步 2: `reservoir_constriction`，R=0.002804 Ω，L3=OVER_TEMPERATURE，总体=INFEASIBLE，accepted: legal design-lattice action, better guarded SCREEN_ONLY R, real 100 V re-solve conducted。
  - 步 3: `continuous_field:neural`，R=4.882e-05 Ω，L3=None，总体=None，rejected: worse SCREEN_ONLY design-lattice R。
  - 步 4: `continuous_field:local`，R=6.369e-05 Ω，L3=OVER_TEMPERATURE，总体=INFEASIBLE，rejected: SCREEN_ONLY R did not improve。
  - 步 5: `continuous_field:neural`，R=5.483e-05 Ω，L3=None，总体=None，rejected: worse SCREEN_ONLY design-lattice R。
  - 步 6: `continuous_field:rbf`，R=4.489e-05 Ω，L3=OVER_TEMPERATURE，总体=INFEASIBLE，rejected: SCREEN_ONLY R did not improve。

## 6. 四问结论

1. **当前动作空间能否生成真正具有高电阻的三维结构？** 六种继承全局动作不能（迂曲度≈1，R 增益≤1.1×）；加入设计格上的间隙感知收缩修复后，可以生成长细连续路径：串联诊断迂曲度 1.99、R 增益 16.7×，短搜索中窄通道候选达到 0.0028041445275291477 Ω。
2. **电阻增益是否在足以解析间隙的物理网格中成立？** 是，但只在 0.2 mm 网格上得到确认：真实搜索中粗格拓扑否决 1 次，被否决候选禁止用粗格 R 排序；理想串联基准的 0.2 mm R 为 0.0006913696813928771 Ω (16.68× 实心坯料)。0.1 mm 最终网格仍 `BLOCKED_COST`，所以这是「间隙可解析网格上的证实」，不是最终精度证实。
3. **是否有候选通过官方 100 V 温度约束的初步验证？** 没有。所有完成 L3 的候选均为 `OVER_TEMPERATURE` → `INFEASIBLE`；`best_feasible` 保持 `None`，诊断代理从未升格。
4. **距离正式 SAC 训练还缺什么？** (a) 0.1 mm 全坯 PDE 的可负担求解器（多重网格/迭代）；(b) 粗格拓扑守卫通过率与修复稳定性；(c) 辐射 0–3 µm 与寿命口径确认；(d) 多步连续动作到长细路径的可靠映射；(e) 官方 100 V 工况本身的可解性确认（UV-100V-CIRCUIT）。

复现（低成本）：
```powershell
python -m naura_topopt p9s3-all --steps 4 --proposals 2 --probe-n 3
python -m naura_topopt p9s-history --history runs/search3d_s3/history.json --fps 4
```

## 附：搜索状态

`SEARCH_COMPLETED_NO_FEASIBLE_CLAIM` — every frame is a real design-lattice action; SCREEN_ONLY resistances and 300 W proxy temperatures are never official 100 V verdicts
