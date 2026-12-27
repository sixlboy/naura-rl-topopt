# 交付清单与复现指令（P7）

> 官方赛题三维物理基座 · 第九阶段
> spec fingerprint `afcea97219416c44` · D5.0×H15.0 mm · 设计格 0.10 mm · 100 V DC
> 本文件所有数值由 `runs/phase9/*.json` 自动生成，无手工数字。


## 1. 交付物

| 交付项 | 位置 |
|---|---|
| 初始三维圆柱几何 | `official3d/voxel.py` · `phase9.run_geom` → `runs/phase9/geometry.json` |
| 几何/设计域配置 | `configs/official3d.yaml` · `official3d/spec.py` |
| 电流与焦耳热求解器 | `official3d/electric.py` → `runs/phase9/electric.json` |
| 热传导与辐射接口 | `official3d/thermal.py` · `official3d/radiation.py` → `runs/phase9/thermal.json` |
| 蒸发公式冲突分析 | `official3d/evaporate.py` → `runs/phase9/evaporation.json` |
| 数值守恒与收敛测试 | `official3d/verify.py` → `runs/phase9/verify.json` |
| 三维可视化 | `official3d/figures9.py` → `figures/phase9_*.png` |
| CAD/STL 接口 | `official3d/export3d.py` → `runs/phase9/geometry/*.stl`（STEP 见下） |
| 复现指令 | `scripts/phase9_commands.ps1` |
| 物理验证报告 | `reports/phase9_*.md` |

## 2. CAD 导出状态

| 格式 | 状态 | 详情 |
|---|---|---|
| STL | `STL_OK` | runs\phase9\geometry\initial_billet.stl · 2720 三角面 · 0.14 MB |
| STEP | **`STEP_BLOCKED`** | STEP export needs a B-rep kernel. Fix (any one): |

> **不会把一个改名成 .step 的 STL 交出去**——那是损坏文件冒充交付物。STEP 需要 B-rep 内核，本机缺失，状态 BLOCKED，修复路径已写入 JSON。


- STL 表面：2720 三角面，面积 340.0 mm²，包围盒 [8.0, 8.0, 15.0] mm。
- The STL is generated at the solver resolution. A manufacturing STL must be produced from the 0.1 mm design voxels; use --resolution 0.0001 for that.


## 3. 复现指令（PowerShell）

```text
# 全部阶段（约 60 s，不训练、不调 COMSOL、不做拓扑优化）
python -m naura_topopt p9-all

# 分步
python -m naura_topopt p9-spec          # P0 冻结官方问题
python -m naura_topopt p9-geom          # P1 设计格几何 + 体积守恒
python -m naura_topopt p9-electric      # P2 电流/焦耳热/100V 判定
python -m naura_topopt p9-radiation     # P3 两波段 + 视角因子 + 遮挡
python -m naura_topopt p9-thermal       # P3 稳态 + 瞬态
python -m naura_topopt p9-evaporation   # P4 蒸发符号审计
python -m naura_topopt p9-verify        # P5 数值验收
python -m naura_topopt p9-eval          # P6 统一评价 + 电阻收敛
python -m naura_topopt p9-export        # P7 STL / STEP
python -m naura_topopt p9-render        # P7 图 + 报告

# 只看计划，不做计算
python -m naura_topopt p9-all --dry-run

# 设计格 STL（0.1 mm，制造用，较慢）
python -m naura_topopt p9-export --resolution 0.0001
```


## 4. 本阶段明确没做的事

| 项目 | 原因 |
|---|---|
| SAC / RL 训练 | 任务书明确禁止；且奖励前提未定 |
| 三维拓扑优化 | P1–P6 未全部验收前不设计优化接口 |
| COMSOL 交叉验证 | 本机无 COMSOL，标 BLOCKED，不伪造 |
| 0.1 mm 全坯料物理求解 | 296400 未知量，本机预算不可承受；求解网格必须粗化 |
| 凹谷蒸汽压反扩散 | 需 DSMC 或连续介质耦合，未建模 |
| 官方评分复算 | SCORING_2026_07_02 未核实，不引用分值得出结论 |

## 5. 与 v4 的关系

v4 二维多热源双冷板模型（`configs/demo_2d_v4.yaml`、`runs/phase8/`、`reports/phase8_*.md`）**保持原样、未被覆盖**，但已降级为**独立 DEMO**：它是算法、接口与测试的练兵场，**不是**本赛题的物理模型。`official3d/` 与本工程其余部分双向独立：它不 import v4 的任何模块，v4 也不 import 它。


## 6. 六个必答问题的数据依据

每题先给结论，再给生成结论的 JSON 字段名——审阅者可以逐条回到`runs/phase9/*.json` 复核，不必相信本文件的文字。

### ① 100 V 实心圆柱为何不能安全工作

| 量 | 值 | 来源字段 |
|---|---|---|
| 等温 300 K 的电流 | 2.463e+06 A | `isothermal_100V.I_A` |
| 等温 300 K 的功率 | 2.463e+08 W | `isothermal_100V.P_W` |
| 3273 K 时坯料电阻 | 6.883e-04 Ω | `feasibility_bound.resistance_at_limit_Ohm` |
| 该电阻上 100 V 的功率 | 1.453e+07 W | `feasibility_bound.power_at_limit_W` |
| 同温度全表面的辐射容量 | 509.2 W | `feasibility_bound.radiative_capacity_at_limit_W` |
| 功率 / 容量 | 28,531.2 × | `feasibility_bound.power_over_capacity` |
| 维持 3273 K 所需的端电压 | 0.592 V | `feasibility_bound.equivalent_terminal_voltage_V` |
| 到 3273 K 的绝热下界时间 | 1.860e-04 s | `feasibility_bound.time_to_limit_s` |
| 耦合求解实测状态 | `OVER_TEMPERATURE` | `official_100V_coupled.status` |

**结论**：`INFEASIBLE_BY_ORDERS_OF_MAGNITUDE`。这不是数值精度问题，而是量级问题——功率比同温度表面辐射容量高 28,531.2 倍，平衡只需要 0.592 V，官方 100 V 高出了三个数量级。耦合求解因此不返回温度，只返回 `OVER_TEMPERATURE` 熔断标记；该标记里的 2.347e+07 K **不是温度预测**，而是在此功率下 8000 K 以下不存在稳态解，求解器拒绝编造一个。


> 任务书要求不得自行更改官方 100 V，本条严格遵守：官方工况原样保留并如实判为不可行；低电压/给定功率只作 `DIAGNOSTIC_NOT_OFFICIAL`，从不冒充实测官方工况。


### ② 三维形状变化能否提高电阻、从而改善辐射输出

| 结构 | 设计体素 | R | 三维对一维超出 | P(0–3 µm) | T_max | 状态 |
|---|---|---|---|---|---|---|
| billet_a0.00 | 296400 | 5.654e-04 Ω | -0.00% | 282.3 W | 2,563.4 °C | `OK` |
| barrel_a+0.50 | 296400 | 7.028e-04 Ω | +3.65% | 281.6 W | 2,513.4 °C | `OK` |
| barrel_a-0.50 | 296400 | 6.978e-04 Ω | +3.48% | 282.8 W | 2,605.7 °C | `OK` |
| barrel_a+0.80 | 296400 | 0.001155 Ω | +8.25% | 281.3 W | 2,495.3 °C | `OK` |

同一 300 W 输入下，四个结构的 0–3 µm 有效出射功率极差只有 0.005489 相对（281.3 W – 282.8 W），而电阻从 5.654e-04 Ω 变到 0.001155 Ω，最高温度差 110.4 K。

> 机理：功率给定时，辐射出射功率由能量守恒锁定（P_rad_total ≈ P_in），形状只能改变它的**光谱分布**与**表面温度**，不能改变总量。所以「改形状提高辐射输出」这个命题在给定功率下**不成立**；形状唯一确定能抬高的是**电阻**，进而降低达到同一功率所需的电压。


要把电阻抬到 100 V 下只耗 509.2 W 所需的水平：

| 量 | 值 | 来源字段 |
|---|---|---|
| 实心坯料电阻 | 6.883e-04 Ω | `headroom.R_solid_billet_Ohm` |
| 所需的电阻 | 19.64 Ω | `headroom.R_required_Ohm` |
| 需要的增益 | 28,531.2 × | `headroom.resistance_gain_required` |
| 固定体积下所需导电路径长度 | 2.534 m | `headroom.path_length_required_m` |
| 对应等效方丝边长 | 3.409e-04 m | `headroom.equivalent_wire_side_m` |
| 需要折叠的道数 | 168.9 | `headroom.passes_required` |
| 平面内所需线间距 | 4.736e-05 m | `headroom.planar_pitch_required_m` |
| 平面内可排布 | `False` | `headroom.planar_packing_feasible` |
| 分辨率允许的 R 上限 | 2,653.7 Ω | `headroom.R_max_Ohm` |
| 该上限对应的最小功率 | 3.768 W | `headroom.P_min_W` |

**结论**：固定体积下 R ∝ ρL²/V，唯一杠杆是**路径长度**，而路径长度被体积与分辨率封顶。`achievable = True` 是**必要条件**，不是设计：它只说明所需电阻在分辨率允许的范围内，而平面内 4.736e-05 m 的间距低于两个体素，说明这个范围**不能靠平面蛇形**拿到，必须用三维折叠，且折叠本身会引入自遮挡与局部过热——本阶段没有做这个设计，也不该在物理基座验收前做。


### ③ 体积与电极位置是否严格保持

| 结构 | 目标体素 | 投影前 | 删除/添加 | 精确命中 | 投影后 | 连通 | 孤立单元 |
|---|---|---|---|---|---|---|---|
| billet_a0.00 | 296400 | 296400 | 0 / 0 | `True` | 296400 | `True` | 0 |
| barrel_a+0.50 | 296400 | 294448 | 0 / 1952 | `True` | 296400 | `True` | 0 |
| barrel_a-0.50 | 296400 | 296424 | 24 / 0 | `True` | 296400 | `True` | 0 |
| barrel_a+0.80 | 296400 | 294440 | 0 / 1960 | `True` | 296400 | `True` | 0 |

> 体积不是在连续意义上「差不多相等」，而是在 0.1 mm 设计格上**整数相等**：所有结构都被投影到同一个整数体素数，这个整数**就是**体积约束本身。若只按解析体积生成形状，粗化后各结构的体素数会不同（实测差 3–8 个体素），那就已经违反官方「体积严格相等」。

| 检查 | 对象 | 状态 | 误差 |
|---|---|---|---|
| V1_volume | voxel volume of the initial billet at h=1.0 mm | `INFO` | -18.51% |
| V1_volume | voxel volume of the initial billet at h=0.5 mm | `PASS` | +1.86% |
| V1_volume | voxel volume of the initial billet at h=0.2 mm | `PASS` | -1.40% |
| V1b_volume_official | voxel volume at the official 0.1 mm design grid | `PASS` | +0.64% |
| V11a_electrode | electrode pads present on both end faces | `PASS` | — |
| V11b_connectivity | single current-carrying component | `PASS` | +0.00% |
| V11c_open_circuit | electrode B reachable from electrode A | `PASS` | — |

> 电极处理：两个电极盘所在的体素集合写进 `meta['fixed']`，投影与粗化都把它们冻结，材料增减不允许动它们；辐射面片生成时电极接触面被排除，避免把不参与辐射的金属接触面算成散热面。


### ④ 基础三维电–热–辐射求解是否可靠

| 检查项 | 网格/工况数 | 状态 | 最大误差 |
|---|---|---|---|
| V1_volume | 3 | INFO/PASS | 0.1851 |
| V1b_volume_official | 1 | PASS | 0.006369 |
| V1c_area | 4 | INFO/PASS | 0.02424 |
| V2_resistance | 3 | PASS | 5.440e-14 |
| V2b_resistance_continuum | 3 | INFO | 0.1454 |
| V2c_series_reference | 4 | INFO/PASS | 0.1594 |
| V2d_three_d_excess | 4 | PASS | 0.08253 |
| V3_current_conservation | 1 | PASS | 3.781e-16 |
| V4_joule_balance | 1 | PASS | 1.621e-14 |
| V5_energy_balance | 1 | PASS | 5.406e-06 |
| V5b_voltage_power_P | 1 | PASS | 0.007979 |
| V5c_voltage_power_T | 1 | PASS | 0.002495 |
| V5d_official_100V | 1 | PASS | 0 |
| V5e_power_over_capacity | 1 | PASS | 4.837e+05 |
| V6_transient_capacity | 1 | PASS | 2.107e-09 |
| V7_gray_radiation | 2 | PASS | 1.137e-07 |
| V8_planck | 3 | PASS | 1.071e-04 |
| V8b_stein | 1 | PASS | 1.110e-16 |
| V9_occlusion | 2 | PASS | 0.09223 |
| V9b_shadow | 1 | PASS | 0 |
| V10_mesh | 1 | INFO | 0 |
| V10b_selfview | 1 | INFO | 0.008544 |
| V11a_electrode | 1 | PASS | 0 |
| V11b_connectivity | 1 | PASS | 0 |
| V11c_open_circuit | 1 | PASS | 0 |

**验收结论**：44 项检查 → PASS 35 / INFO 9 / FAIL 0 / BLOCKED 0，gate `PASS`。FAIL 为 0 是硬要求：任何一项守恒律不闭合，物理基座就不能当作优化目标。


> 可靠性的**边界**必须一起读：①COMSOL 交叉验证 BLOCKED（本机无 licence），所以「与商用求解器一致」这句话本阶段不成立；②0.1 mm 全坯料（296400 未知量）的物理求解本机跑不动，所有物理量都在 0.5 mm / 0.2 mm 求解网格上得到；③离散解析参照只能证明**离散格式**实现正确，不能证明**连续方程**选对了——后者靠灰体、Planck、视角因子三组独立解析基准兜底。


### ⑤ 还有哪些条件需要官方澄清

| 编号 | 需要澄清的问题 | 本阶段如何处理 |
|---|---|---|
| `V100_CIRCUIT` | 100 V 是否为器件端电压？是否有串联限流/母线条件？ | 按官方原文保留 100 V 不变；把它作为 OVER_TEMPERATURE 如实上报；另设 DIAGNOSTIC 低电压/给定功率工况做数值验证，绝不冒充官方工况。 |
| `ENVELOPE` | 优化后的外形允许扩展到多大空间范围？ | 默认设计包络取同心圆柱 D8xH15（外扩 1.5 mm），并显式标记 ENVELOPE_UNVERIFIED；同时提供 confined 变体（包络=初始圆柱，仅减材）做敏感性对照。 |
| `EVAP_SIGN` | 蒸发公式 B 的符号冲突：印刷为 B ~= -1.023e5，但只有 +1.023e5 能复现官方图 1。 | 保留 official_literal 与 physical_sign 两种来源并列出数值差异；在官方确认前不宣布任何绝对寿命或寿命评分可信（见 evaporate.py）。 |
| `SCORING_2026_07_02` | 2026-07-02 对'性能达成度'的评分微调原文。 | 评分表标 SCORING_VERSION_UNVERIFIED；本阶段报告不引用分值得出结论。 |
| `LIFETIME_METHOD` | 寿命的完整判定方法：特征尺度 L_i 如何选取、如何从有限时长外推到失效。 | 实现多个候选 L_i（直径、高度、最小截面、表面积当量直径）并给区间；标 LIFETIME_DEFINITION_AMBIGUOUS。 |
| `ELECTRODE_AREA` | 电极接触面积与接触热阻。 | 默认电极盘 r <= 2.5 mm、厚度 1 个设计体素，端面视为被电极覆盖（绝热、不辐射）；标 ELECTRODE_AREA_UNVERIFIED。 |
| `UNIFORMITY_DEF` | '温度分布均匀性'的定义式（标准答案可能用 std/mean 或 (Tmax-Tmin)）。 | 同时输出 std、std/mean、(Tmax-Tmin)、以及体积加权版本。 |
| `ITERATION_DEF` | '迭代次数 <= 500 次'中'一次'的定义（一次 PDE 求解？一次动作？）。 | 不假设；在 readiness 报告里给出两种口径下的预算表。 |

> 这 8 项**没有被静默补全**。每一项都有一条「本阶段如何处理」的可执行规则：在官方答复前，相关数字只作内部对照，不与官方口径比较，也不据此下结论。


### ⑥ 是否已经具备开始三维 RL 的条件


**结论：不具备。**

| 前置条件 | 状态 | 说明 |
|---|---|---|
| 几何/设计域 | `PASS` | 0.1 mm 设计格 + 整数体积投影 + 冻结电极 + 连通检测 |
| 电流与焦耳热 | `PASS` | 电流守恒、焦耳平衡、三电阻参照全部闭合 |
| 热传导与辐射 | `PASS` | 灰体/Planck/视角因子/遮挡四组基准，44 项 gate PASS |
| 蒸发与寿命 | `BLOCKED` | `EVAP_SIGN unresolved and L_i undefined: no design life is declared. Only the ratio between variants and the range across candidate scales are reported.` |
| 官方工况可行性 | `INFEASIBLE_BY_ORDERS_OF_MAGNITUDE` | 100 V 量级上不可行，需官方澄清电路条件 |
| 奖励函数的物理前提 | `UNRESOLVED` | 给定功率下形状不改变辐射总量，纯「最大化有效辐射功率」的奖励几乎无梯度 |
| SAC 训练 | `UNTRAINED` | 任务书禁止本阶段训练；训练需用户手动启动 |

> 缺的不是代码，是**奖励方向**。本阶段最硬的一条结论是：在官方 100 V 下不存在稳态，而在给定功率下辐射总量又被能量守恒锁定。这意味着「拓扑优化提高有效辐射功率」这句话，要么依赖官方澄清的电路条件（限流/母线），要么只能靠提高**电压耐受**（即提高电阻）来间接实现——而后者是一个与温度、寿命强耦合的约束满足问题，不是一个可以直接喂给 SAC 的稠密奖励。在这一点被官方或物理结论解决之前开始训练，只会得到一个在错误目标上收敛的策略。
