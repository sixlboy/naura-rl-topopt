# 阶段六 · 交付报告：物理目标重构与拓扑优化可行性验证

> 工程：`.` — NAURA-RL-TopOpt（半导体温控部件智能拓扑优化）
> 标记：**`DEMO / NOT OFFICIAL`**。全部数字来自本机真实稀疏求解，无插值、无代理、无手填。
> 报告日期：2026-11-21　阶段：六　测试：**85 PASS / 1 SKIP**
> 本阶段**未**启动正式 SAC 训练、未启动代理模型训练、未运行 COMSOL、未修改执行策略。

---

## 0. 四个终问的回答（先给答案）

### Q1「原模型（`demo_2d`，21×15 / 41×29）的数值是否可靠？」

**不可靠。不是离散误差，而是模型本身有三处错误 + 一处 bug。**

| 缺陷 | 性质 | 量化证据 |
|---|---|---|
| 顶面对流边界从未生效 | **代码 bug** | `np.flatnonzero(idx[-1,:])` 返回切片内偏移 0…nx−1，即第 0 行 Dirichlet 钳位行；`h·A·(T−T∞)≡0` |
| 固定环 3.2 mm 小于粗网格单元 | **几何不可分辨** | 21×15 环被打成 **3 个不连通分量**（17 节点）；41×29 起才是闭合框（75 节点） |
| 热源与设计域重叠 | **物理不自洽** | 21×15 有 0 个、41×29 有 17 个、161×113 有 390 个热源节点落在设计域内 → 可被"优化掉" |
| 体热源按节点计数而非面积积分 | **离散格式缺陷** | Q = 1.543/1.457/1.429/1.591/1.400/1.480 W，极差 **12.4%** |
| 评估窗口行数随网格漂移 | **泛函不一致** | 1 / 2 / 4 / 7 / 9 行节点，节点平均不是同一个泛函 |

消融实验（一次只修一处，`reports/phase6_mesh_convergence.md` §2）：

| 变体 | 21→161 六网格目标值极差 | 单调收敛 | 拟合阶 q |
|---|---:|---|---:|
| A0 只修对流 | 22.57 K | 否 | — |
| A1 + 面积加权载荷 | 23.16 K | 否 | — |
| A2 + 固定线泛函 | 23.15 K | 否 | — |
| A3 + v2 几何（仍用 v1 物理） | 86.89 K | **是** | **0.91** |
| V2 完整 v2 模型 | **8.69 K** | **是** | **0.91** |

→ 载荷与泛函都**不是**主因（A1、A2 几乎不动），**几何碎裂才是**。修掉几何后序列第一次单调。
能量守恒本身一直是闭合的（相对不平衡 ≤ 6×10⁻¹⁰），**求解器没问题，方程有问题**。

**结论**：21×15 的 33.40 K 与 41×29 的 62.09 K 不可比，二者是两个不同的物理问题；
据此得出的阶段五结论（"Original 支配所有优化结构"）**作废**。

### Q2「目标函数是否有工程物理意义？」

**取决于用哪一个。三个候选目标的判定完全不同。**

| 目标 | v1 无约束 argmin | v1 动态范围 | v2 argmin | v2 动态范围 | 判定 |
|---|---|---|---:|---:|---|
| `J_target`（RMSE vs target_T） | V=0（空） | 1.66 K | V=1（满） | 65.21 K | **否**：是一个"答案旋钮"，改配置数字就翻转最优体分数 |
| `J_uniform`（表面 std） | V=0 | 0.63 K | V=1 | **0.0076 K** | **否**：v2 芯片面是 k=180 金属，表面温差只有 0.011 K，低于离散误差 |
| `J_excess`（过余温度 = R_th·Q） | V=0（退化，因约束失效） | 2.22 K | V=1（约束最优） | 65.21 K | **是**：物理量明确、可跨工况/材料比较、单调可解释 |

`J_target` 的机理：`RMSE² = std² + bias²`，最优解就是"平均温度恰好等于 target"的那个设计。
扫描 `target_T` 从 300→380 K，v1 的最优体分数从 0 跳到 1，v2 从 1 滑到 0。
**用它做优化等价于把答案写进目标函数。**

→ 推荐目标：`min mean(T_chip_face)`（= `J_excess` + 300 K，等价于最小化 `R_th`），
约束 `V_design ≤ cap`（上限，非等式），均匀性只作诊断指标。

### Q3「修正后是否有可验证的改善空间？」

**有，而且是首次出现"优化显著优于 Original"。**

| 层级 | 量 | 数值 | 占总可改善量 |
|---|---|---:|---:|
| 有没有一条连通通路 | 空设计 → 1 条鳍 | **−61.35 K** | **94%** |
| 通路上摆几个鳍（布局自由度） | 1 鳍 → 6 鳍 | **−3.30 K** | 5% |
| 最优拓扑 vs 同体积随机布局 | 355.50 → 300.99 K | **−54.52 K** | — |
| 最终最优 vs Original | 365.31 → 300.99 K | **−64.33 K（−17.6%）** | 100% |

v2 基准（61×43，Q=0.137 W，`objective=mean`，cap_design=0.15）：

| 方法 | J [K] | V_design | 可行性 | 相对 Original | PDE |
|---|---:|---:|---|---:|---:|
| Original | 365.31 | 0.000 | PASS | +0.00 | 0 |
| Uniform-Grey（连续） | 320.23 | 0.150 | PASS | +45.08 | 0 |
| **Fins-4** | **300.99** | 0.093 | PASS | **+64.33** | 0 |
| SIMP-MMA | 334.69 | 0.149 | PASS | +30.63 | 27 |
| BESO-from-SIMP | 363.31 | 0.026 | PASS | +2.00 | 9 |
| BESO-from-Fins | 301.99 | 0.047 | PASS | +63.32 | 41 |
| **MultiStart** | **300.99** | 0.122 | PASS | **+64.33** | 85 |
| VolMatched-Random | 355.50 | 0.122 | **FAIL**（96 个断岛） | +9.81 | 3 |

2× 网格细化（121×85，精确嵌套上采样）：7 个二值结构最大漂移 **1.72 K（0.5%）**，
**前三名顺序与分组边界完全不变**，最优与 Original 的差距 64.33→64.72 K。

**但必须同时报告一条对 RL 不利的发现**：最优方法 MultiStart（85 次 PDE）与
零次 PDE 的启发式 Fins-4 相差 **0.0006 K**。在这个设计域尺寸（84 mm × 23 mm、
单热源、单冷板、直通几何）下，最优结构就是一个"鳍数最优的直鳍阵列"，
**拓扑自由度没有被真正用上**。

### Q4「何种条件下值得继续 RL 拓扑优化？」

给出可执行的**准入判据**（全部满足才值得投入 RL）：

| # | 判据 | 阈值 | 当前状态 |
|---|---|---:|---|
| C1 | 布局余量 ≫ 评价噪声 | `layout_headroom > 5 × 网格离散不确定度` | §4.1：3.30 K vs 3.78 K → **不满足**（900:1） |
| C2 | 最优结构不是简单周期阵列 | 最优与最佳直鳍差 > 5 K | 0.0006 K → **不满足** |
| C3 | 目标函数在大部分设计节点上有非零梯度 | `median\|dJ/dρ\| / max\|dJ/dρ\| > 1e-3` | 1.2e-14 / 1.2e-2 = 1e-12 → **不满足** |
| C4 | 存在多工况/多物理耦合，使"最优布局"依工况而变 | ≥ 2 个工况，最优结构不同 | 未构建 → **未验证** |
| C5 | 单次评价成本高到需要策略摊销 | PDE/评价 > 1 s 且 PDE 预算 > 10³ | 单次 PDE ~0.1 s（61×43）→ **不满足** |

**当前（`demo_2d_v2`）五项判据全部或大部不满足 → 不建议直接在本问题上投产 RL。**

**值得继续的条件（任一成立即可重新评估）**：

1. **放宽对比度**：`k_solid/k_void` 从 900 降到 100–300，布局余量升到 8.7–18.7 K（C1 可通过）。
   物理上对应**低导热填料/聚合物基复合材料**，而不是铜/铝散热器。
2. **让几何强制产生布局自由度**：多热源、多冷板、障碍物、非矩形设计域、各向异性材料。
   此时"直鳍"不再是可行解，C2 可满足。
3. **引入多工况**：不同热源位置/功率分布，要求结构对工况族鲁棒（C4）。
   这是 RL 相对单工况 SIMP 真正有优势的场景。
4. **提高单次评价成本**：换 3D 或 COMSOL 后端（0.1 s → 10²–10³ s），策略摊销才有意义（C5）。

在满足 1+2（或 2+3）之前，**建议用确定性方法（多起点 + 直鳍族 + BESO 微调）作为基线**，
把 RL 定位为"当布局余量 >20 K 时再上"的储备手段，而不是当前阶段的主线。

---

## 1. 六项任务交付清单

| 任务 | 状态 | 产物 | 报告 | 核心结论 |
|---|---|---|---|---|
| 一、网格收敛与一致性 | **DONE** | `runs/mesh_*/mesh_study.json`、`fig1`、`fig2` | `phase6_mesh_convergence.md` | 6 网格嵌套族；A0–A3 消融；v2 收敛 q=0.91、极差 8.69 K；原差异源于几何碎裂 |
| 二、传热机理审计 | **DONE** | `runs/thermal_*/thermal_audit.json`、`fig3`×2 | `phase6_thermal_mechanism.md` | 发现并修复对流行 bug；v1 评估面在空腔内；R_th∝1/k_void 跨 5 数量级 → void 低导热非绝热 |
| 三、目标函数可行性 | **DONE** | `runs/objective_*/objective_study.json`、`fig4`、`fig5` | `phase6_objective_feasibility.md` | `J_target` 是旋钮、`J_uniform` 不可用、`J_excess` 可用；三目标动态范围全部量化 |
| 四、设计域与约束重构 | **DONE** | `geometry/demo_2d_v2.py`、`configs/demo_2d_v2.yaml` | 同上 §4 | 约束是**上限**；v1 双口径导致上限从未生效；v2 `cap_full` 显式换算 0.2237 |
| 五、新模型统一基准 | **DONE** | `runs/v2bench_20261121_105732/`、`fig6`、`fig7` | `phase6_v2_benchmark.md` | 8 方法同预算；最优 −64.33 K；2× 细化排序稳定；SIMP→二值 gap 33.70 K |
| 六、交付与复现 | **DONE** | 本报告 + `figures/phase6/*`（8 张）+ `scripts/phase6_commands.ps1` | 本文件 | 四问回答 + 遗留问题 + 下阶段判据 |

## 2. 新增/修改的代码资产

| 文件 | 类型 | 说明 |
|---|---|---|
| `src/naura_topopt/physics/heat.py` | **修 bug + 扩能** | 对流行索引 bug；`dirichlet_idx/val/source_weight` 注入；`edge_fluxes`、`node_outflow`、`energy_balance`、`vertical/horizontal_flux_profile`；`objective(kind="mean"/"max")` |
| `src/naura_topopt/physics/mesh_study.py` | 新增 | 嵌套网格族、双线性采样、固定线泛函、A0–A3 消融、收敛阶拟合 |
| `src/naura_topopt/physics/thermal_audit.py` | 新增 | 边界条件审计、热收支、竖直剖面、串联热阻分解、`k_void` 极限研究 |
| `src/naura_topopt/physics/objective_study.py` | 新增 | 体积扫描、target 响应、梯度符号审计、约束审计、布局余量/对比度研究 |
| `src/naura_topopt/physics/metrics.py` | 新增 | `objective_from_metrics()` 单一目标映射（消除 6 处重复三元表达式） |
| `src/naura_topopt/physics/evaluation.py` | 扩展 | `CandidateEvaluation` 加 `temperature_max_K`/`excess_temperature_K` |
| `src/naura_topopt/geometry/demo_2d_v2.py` | 新增 | v2 几何构造 + `describe_geometry()` 不变量审计（区域吸附到 21×15 晶格） |
| `src/naura_topopt/topology/v2_bench.py` | 新增 | 8 方法统一基准、全场 cap 换算、`trim_to_cap`、`fit_fins`、2× 细化核对 |
| `src/naura_topopt/visualization/phase6_figures.py` | 新增 | 7 类图 |
| `src/naura_topopt/cli.py` / `commands.py` | 扩展 | 新增 `mesh-study`、`thermal-audit`、`objective-study`、`v2-bench`（**共 23 命令**） |
| `scripts/render_phase6.py` | 新增 | 从 runs 产物重绘全部 phase6 图 |
| `tests/unit/test_phase6.py` | 新增 | 12 项（嵌套族、载荷网格无关、v1 非收敛、v2 收敛、对流位置、legacy 复现、几何不变量、热平衡、v1 退化、cap 生效、target 翻转、v2 优于 Original） |
| `tests/unit/test_phase4.py` | 修改 | BESO 连通性断言改为"分量数不增加"（对流修复后旧网格环本身碎裂） |
| `tests/unit/test_phase5.py` | 修改 | 新增 `test_phase6_convection_bug_explains_original_dominance`，双向钉住旧结论的成因 |

## 3. 图表清单（`figures/phase6/`）

| 文件 | 内容 | 读法 |
|---|---|---|
| `01_mesh_convergence.png` | 左：v1 族 6 网格目标值（非单调）；右：log-log 误差 vs h 与斜率 1 参考线 | 左图**不是**收敛曲线，正是待审计的对象 |
| `02_geometry_consistency.png` | 6 个网格的物理掩膜 + 固定环连通分量 | 直观看到 21×15 环碎裂、41×29 起闭合 |
| `03_temperature_flux_v1_41x29.png` | 温度场 + 热流箭头 + 热源/评估面/汇标注 | 热量**向下**流向底行；评估线悬在空腔 |
| `03_temperature_flux_v2_61x43.png` | 同上（v2） | 热量**向上**穿过设计域，唯一热路 |
| `04_objective_sweeps.png` | 三目标 × 体积扫描（v1/v2）+ target 响应 | v1 全单调升（退化）、v2 单调降（约束最优） |
| `05_layout_headroom.png` | 三对比度 × 1/2/3/4/6 鳍 | 对比度越低布局余量越大 |
| `06_v2_benchmark.png` | 8 方法超额温度，粗/细网格双柱 | 前四名细网格顺序不变；灰设计无细柱（不可比） |
| `07_v2_designs.png` | 8 个设计的二值布局 | Fins-4 / MultiStart / BESO-from-Fins 均为单连通通路 |

## 4. 测试与验证记录（本阶段最后一次全量复跑）

| 项 | 命令 | 结果 |
|---|---|---|
| 单元测试 | `python -m pytest tests` | **85 passed, 1 skipped**（`test_rl_readiness.py:58` 缺 `stable_baselines3`） |
| 数值验证套件 | `python -m naura_topopt validate` | **11/11 PASS**（`runs/validate_20261121_110048`） |
| CLI 冒烟 | 23 命令 `--help` | **23/23 通过**，0 失败 |
| 字节码编译 | `python -m compileall -q src scripts tests` | **OK** |
| v2 基准可复现性 | 同 seed 二次运行 | 8 行 J 值逐位相同（1e-15 级） |

`test_phase6.py` 的 12 项断言中最关键的三条：

1. `test_area_weighted_load_is_mesh_invariant` —— 6 个网格 Q 全部 = 0.137143 W（绝对容差 1e-12）。
2. `test_convection_is_on_top_row` —— `conv_idx` 必须落在 `iy == ny-1`，防止该 bug 复发。
3. `test_v2_benchmark_beats_original` —— v2 最优二值必须严格优于 Original 至少 30 K。

## 5. 遗留问题（按优先级）

| # | 问题 | 影响 | 建议修法 | 优先级 |
|---|---|---|---|---|
| L1 | `simp.volume_fraction` 双口径：`SimpMmaOptimizer.volume()` 用**设计域**口径，`SolidSearch.cap` / `UnifiedEvaluator.volume_max` 用**全场**口径 | v1 中上限从未真正生效（差 3–4 倍）；跨方法比较需要手工换算 | 在 `RunConfig` 里显式区分 `volume_fraction_design` 与 `volume_fraction_full`，加一次性校验断言；v2 已在 `full_volume_cap()` 里做换算，需回填到 v1 路径 | **高** |
| L2 | `_manufacturing()` 只惩罚"小于 `min_feature²` 的孤立块"，不检查"是否连通到热源与冷板" | `SIMP-MMA` 带 4 个连通分量仍判 PASS | 增加两端口连通性检查（源端 → 冷板端的图连通/BFS） | **高** |
| L3 | 一阶收敛（q=0.91）而非二阶 | 绝对温度带 −1.02% 离散误差；加密到 161×113 仍有 −0.43% | 若要二阶：把评估面放到单元中心（格心型 FV）或做面通量重构；成本较高，暂用 ±1% 不确定度声明 | 中 |
| L4 | `Uniform-Grey` 无法做 2× 细化核对 | 45.08 K 的"体积收益"只在粗网格成立 | 另做连续场加密研究（同一连续密度场在细网格上重解，不做阈值） | 中 |
| L5 | 材料参数为 DEMO 占位（k=180/0.2、h=250、σ_limit） | 全部绝对温度不可外推 | 与官方赛题/COMSOL 对照（当前授权 `UNVERIFIED`、接口 `BLOCKED`） | 中（外部依赖） |
| L6 | 热量全部走单一通路，无接触热阻、无辐射、二维稳态 | 结论不能外推三维 | 需要时升级模型；本阶段明确声明适用范围 | 低 |
| L7 | MultiStart 与 Fins-4 差 0.0006 K，基准"最优"实际不唯一 | "哪个方法最好"在 0.001 K 内无意义 | 报告中已按"同组打平"处理；不要引用排名差 < 1 K 的结论 | 低（已缓解） |

## 6. 下阶段（阶段七）建议

**推荐路线 A：把问题改成"布局自由度真实存在"的版本（首选）**

1. 构造 `demo_2d_v3`：**两个热源 + 一个侧置冷板 + 中央障碍**，设计域连通性必须绕行。
2. 把 `k_ratio` 从 900 降到 300（或引入各向异性 k），使布局余量进入 8–19 K。
3. 在新模型上重跑 v2 基准（8 方法同预算），验证 C1/C2 由"不满足"变"满足"。
4. 只有 C1–C3 满足后，才启动 SAC（届时仍需用户手动启动）。

**推荐路线 B：先补齐可制造性判据与口径统一（低成本、必做）**

- 修 L1（体积双口径）、L2（两端口连通性），重跑 v2 基准，观察排名是否变化。
- 这两项会**收紧**可行性判据，可能使 `SIMP-MMA` 由 PASS 变 FAIL——属于正确行为。

**不建议**：在 `demo_2d_v2` 上直接启动 SAC 训练。
理由：C1/C3/C5 均不满足，训练出的策略只能学到"生成直鳍"，
其表现已被零次 PDE 的 `Fins-4` 达到，投入产出比为负。

## 7. 免责与未验证声明

* 本报告全部数据标记 `DEMO / NOT OFFICIAL`，**不是**官方赛题结果。
* COMSOL 交叉验证 **未执行**（授权状态 `UNVERIFIED`，接口 `BLOCKED`）。
* 正式 SAC 训练、代理模型训练、大规模数据生成 **均未启动**（符合执行约束）。
* 三维、瞬态、接触热阻、辐射、流固耦合 **均未建模**。
* GPU（RTX 5070 Ti）本阶段未使用；全部计算为 CPU 稀疏直接解。
* 所有绝对温度必须附网格标注（61×43，−1.02% 离散不确定度）；Δ 值比绝对值可靠。

---

## 附：复现命令（详见 `scripts/phase6_commands.ps1`）

```powershell
$env:PYTHONPATH = ".\src"
$PY = "E:\Apps\Python312\python.exe"

& $PY -m naura_topopt mesh-study --grids 21 41 61 81 121 161 --output runs
& $PY -m naura_topopt thermal-audit --output runs
& $PY -m naura_topopt objective-study --output runs
& $PY -m naura_topopt v2-bench --output runs
& $PY scripts\render_phase6.py
& $PY -m pytest tests -q
& $PY -m naura_topopt validate
```
