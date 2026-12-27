# 第九阶段三维可视化（phase9v）

> 官方赛题三维物理基座 · 可视化模块交付报告  
> 本文件所有数值由 `runs/phase9v/*.json` 与 `runs/phase9b/*.json` 自动生成，无手工数字。  
> **本轮未训练任何策略，未修改任何物理定义、未改动任何材料/边界参数。**

## 0. 一句话

四个结构里 **0 个满足官方约束、4 个不满足**。唯一在 100 V 下有稳态解的那个（`candidate_meander`）峰值温度 3554 K，超出 3273.15 K 上限 281 K —— **求解器收敛不等于设计可行**，本报告与页面都不再把它写成 feasible。


## 1. 交付了什么

| 产物 | 文件 | 性质 |
|---|---|---|
| 形状演化动画 | `runs/phase9v/morph.mp4`, `morph.gif`, `morph_frames/*.png` | **演示插值** · `DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY` + 每帧 `DEMO / UNCONSTRAINED INTERPOLATION` |
| 演化清单 | `runs/phase9v/morph_manifest.json` | 逐帧体素数/连通块/体积 + 端点 hash + 显式声明非优化轨迹 |
| 一致性审计 | `runs/phase9v/consistency_audit.json` | R = 3.774 Ω 与 3.034 Ω 的逐因子分解 + morph 端点复核 |
| 设计历史动画 | `runs/phase9v/history.mp4`, `history.gif`, `history_frames/*.png` | **ACTUAL OPTIMIZATION HISTORY** · `OK`, 12 帧真实搜索结构，零插值 · 源 `runs/search3d/history.json` |
| 关键结构物理场 | `runs/phase9v/fields/<结构>/*.png` | 真实求解场；无解处为占位图 |
| 结构数值 | `runs/phase9v/structures.json` | 七个约束状态 + 几何 hash + 两种网格的体积 |
| 离线页面 | `runs/phase9v/review.html` | 相对路径，双击可看 |
| 本报告 | `reports/phase9_visualization.md` | 由上述 JSON 生成 |


**真实 vs 演示，逐项分清：**

| 内容 | 是真实求解结果吗 | 依据 |
|---|---|---|
| `initial_barrel` 的几何与温度场 | **是** | `solid_cylinder` + `solve_prescribed_power`（300 W 诊断） |
| `candidate_*` 的几何 | **是**（构造形状，非优化结果） | `feasibility.boustrophedon`，与 phase9b 同一实现 |
| `candidate_meander` 的 100 V 温度场 | **是** | `solve_operating_point` 收敛，`solver_status=CONVERGED`；但 `thermal_constraint_status=VIOLATED` |
| `compare_1/2` 的 100 V 温度场 | **否**（无稳态解） | `ABORTED_OVER_TEMPERATURE` → 占位图 `NO STEADY STATE SOLUTION` |
| `morph` 的每一中间帧 | **否** | 两个静态结构之间的 occupancy 插值（测地距离调度），求解器从未从 A 走到 B |
| 设计历史动画 | **是** | `phase9s` 小规模真实搜索：每帧是搜索器实际产生的结构，含 accepted/rejected，零插值；见 `ACTUAL OPTIMIZATION HISTORY` |


## 2. 每个结构究竟是什么（七个状态，不是一句话）

| 结构（展示名） | key | solver | thermal | volume | connectivity | electrode | radiation | **overall** |
|---|---|---|---|---|---|---|---|---|
| `initial billet  D5 x H15` | `initial_barrel` | `ABORTED_OVER_TEMPERATURE` | `VIOLATED` | `PASS` | `PASS` | `PASS` | `BLOCKED_RADIATION_GEOMETRY` | **`INFEASIBLE`** |
| `meander  w=0.5 mm  p=1.0 mm` | `candidate_meander` | `CONVERGED` | `VIOLATED` | `PASS` | `PASS` | `PASS` | `UNVERIFIED` | **`INFEASIBLE`** |
| `meander  w=1.0 mm  p=1.5 mm` | `candidate_compare_1` | `ABORTED_OVER_TEMPERATURE` | `VIOLATED` | `VIOLATED` | `PASS` | `PASS` | `UNVERIFIED` | **`INFEASIBLE`** |
| `meander  w=0.5 mm  p=1.5 mm` | `candidate_compare_2` | `ABORTED_OVER_TEMPERATURE` | `VIOLATED` | `PASS` | `PASS` | `PASS` | `UNVERIFIED` | **`INFEASIBLE`** |


### 2.1 判定口径

- `solver_status`：`CONVERGED` / `ABORTED_OVER_TEMPERATURE` / `ABORTED_DIVERGED` / `NOT_SOLVED`。只说明耦合求解有没有不动点。
- `thermal_constraint_status`：`T_max <= T_limit = 3273.15 K`。**无稳态解时判 `VIOLATED` 而不是 `UNVERIFIED`** —— 热求解器在 8000 K 中止，证明 8000 K 以下不存在不动点，因此 3273.15 K 以下更不存在。这是证明，不是空白。
- `volume_constraint_status`：在 **0.1 mm 设计格**上比较整数体素数与官方 296 400。0.5 mm 解网格是同一标称设计的另一种栅格化，体积不同（见 §3），不能拿来判约束。
- `connectivity_status`：6 邻域连通块数 = 1，且无悬浮材料。
- `electrode_status`：两个端子面各有 > 0 个接触体素；接触面积为 0 意味着该夹具处没有电流通路。
- `radiation_validation_status`：目标值本身的数值可信度，**不参与可行性判定**。圆柱面取值 `BLOCKED_RADIATION_GEOMETRY`（phase9b 实测：同一解析圆柱在四个栅格相位下 0–3 µm 逃逸功率相差 11.3 %）；直角折返结构取 `UNVERIFIED`（没有曲面阶梯问题，但也没有独立基准）。
- `overall_feasibility`：`FEASIBLE` 仅当 thermal / volume / connectivity / electrode 全部 `PASS`。任一 `VIOLATED` → `INFEASIBLE`；无 `VIOLATED` 但有 `UNVERIFIED` → `UNDETERMINED`。


### 2.2 逐项证据

| 结构 | 检查项 | 结论 | 依据 |
|---|---|---|---|
| `initial_barrel` | `thermal_constraint_status` | **`VIOLATED`** | no steady state exists below the 8000 K abort temperature, therefore none below the 3273.15 K limit; the diverging iterate had already passed 2.35e+07 K, which is not a temperature |
| `initial_barrel` | `volume_constraint_status` | **`PASS`** | 296400 design cells vs 296400 allowed (+0.00 %) |
| `initial_barrel` | `connectivity_status` | **`PASS`** | one 6-connected body, no floating material |
| `initial_barrel` | `electrode_status` | **`PASS`** | 80 + 80 contact cells on faces z=0 / z=29 |
| `candidate_meander` | `thermal_constraint_status` | **`VIOLATED`** | T_max 3553.6 K exceeds 3273.15 K by 280.4 K |
| `candidate_meander` | `volume_constraint_status` | **`PASS`** | 246225 design cells vs 296400 allowed (-16.93 %) |
| `candidate_meander` | `connectivity_status` | **`PASS`** | one 6-connected body, no floating material |
| `candidate_meander` | `electrode_status` | **`PASS`** | 40 + 40 contact cells on faces z=0 / z=30 |
| `candidate_compare_1` | `thermal_constraint_status` | **`VIOLATED`** | no steady state exists below the 8000 K abort temperature, therefore none below the 3273.15 K limit; the diverging iterate had already passed 1.45e+04 K, which is not a temperature |
| `candidate_compare_1` | `volume_constraint_status` | **`VIOLATED`** | 491590 design cells vs 296400 allowed (+65.85 %) |
| `candidate_compare_1` | `connectivity_status` | **`PASS`** | one 6-connected body, no floating material |
| `candidate_compare_1` | `electrode_status` | **`PASS`** | 54 + 54 contact cells on faces z=0 / z=31 |
| `candidate_compare_2` | `thermal_constraint_status` | **`VIOLATED`** | no steady state exists below the 8000 K abort temperature, therefore none below the 3273.15 K limit; the diverging iterate had already passed 9.7e+03 K, which is not a temperature |
| `candidate_compare_2` | `volume_constraint_status` | **`PASS`** | 127870 design cells vs 296400 allowed (-56.86 %) |
| `candidate_compare_2` | `connectivity_status` | **`PASS`** | one 6-connected body, no floating material |
| `candidate_compare_2` | `electrode_status` | **`PASS`** | 26 + 26 contact cells on faces z=0 / z=30 |


体积的两种网格（这也是 §3 的起点）：

| 结构 | 0.5 mm 解网格 [mm³] | 相对官方 | 0.1 mm 设计格 [mm³] | 相对官方 | 0.5 mm 块展开到 0.1 mm [格] |
|---|---|---|---|---|---|
| `initial_barrel` | 300.00000 | +1.215% | 296.40000 | +0.000% | 3.000000e+05 |
| `candidate_meander` | 271.87500 | -8.274% | 246.22500 | -16.928% | 2.718750e+05 |
| `candidate_compare_1` | 552.25000 | +86.319% | 491.59000 | +65.854% | 5.522500e+05 |
| `candidate_compare_2` | 148.25000 | -49.983% | 127.87000 | -56.859% | 1.482500e+05 |


> 同一标称折返路径：0.1 mm 原生栅格化 246 225 格，0.5 mm 栅格化再展开到 0.1 mm 是 271 875 格，相差 **10.4 %**。这是两个离散化，不是误差；体积约束一律用前者（设计格），解算一律用后者（物理网格）。


## 3. 为什么 phase9b 是 3.774 Ω、phase9v 是 3.034 Ω

| 量 | phase9b（0-D 均匀线） | phase9v（三维场） |
|---|---|---|
| 模型 | 0-D uniform wire, R = fold * rho(T_limit) * L^2 / V | 3-D electric + thermal + radiosity solve on a voxel solid |
| 来源 | `runs/phase9b/feasibility.json:design_points` | `runs/phase9v/structures.json` → `candidate_meander` |
| 几何 hash | — | `sha256:307911669fe8e14304c9e49acf644c66` |
| 路径长度 L [m] | 1.1781 | 1.0870 |
| 体积 V [mm³] | 294.52431 | 271.87500 |
| 体积口径 | analytic billet pi R^2 H (constant by construction) | voxel count at h = 0.5 mm |
| 电阻率 ρ [Ω·m] | 9.0102e-07 | 6.9822e-07 |
| ρ 口径 | evaluated once at T_limit = 3273.15 K | inverted from R*V/L^2 -- a series average of rho(T(x)) along the real current path |
| 折叠因子 | 0.8889 | 0.8983 |
| R [Ω] | **3.7741** | **3.0344** |
| P@100 V [W] | 2649.6062 | 3295.4959 |
| 温度 [K] | 2855.8502（0-D 集总） | T_max 3553.5928 / T_mean 3256.8501 |


**比值逐因子分解**（`R_9b/R_9v`，四项乘积恒等）：

| 因子 | 数值 | 读法 |
|---|---|---|
| 路径长度² `(L_9b/L_9v)²` | 1.1746 | 9b uses the optimal packing length 1178.1 mm; the discretised path is 1087.0 mm (-7.7 %). R ~ L^2, so this factor is 1.1746. |
| 体积取倒数 `V_9v/V_9b` | 0.9231 | the voxel solid holds 92.3 % of the analytic billet volume (-7.7 %), and R ~ 1/V. |
| 电阻率取值 `ρ(T_limit)/ρ_eff` | 1.2905 | 9b evaluates rho once at the temperature limit; the field never reaches it uniformly, so the effective rho is lower. |
| 9b 折叠因子 | 0.8889 | 9b multiplies by a measured fold of 0.8889; the 3-D solve contains its own geometry, so applying it twice would double-count. |
| **乘积** | **1.2438** |  |
| **实测比值** | **1.2438** |  |
| 恒等残差 | 0 | 四项定义式相乘必须逐位等于实测比值 |


**四项之外没有剩下任何东西**，所以差值被完整归因。但有一件事是 0-D 模型结构上无法表达的：`ρ` 是场。因为 `σ = 1/ρ`，电流会往温度低、电阻率小的位置挤，沿真实路径的**串联平均** `ρ_eff` 低于 `ρ(T_mean)`。实测 `ρ_eff/ρ(T_mean) = 0.779`：若用单一 `ρ(T_mean)` 代入均匀线公式会得到 3.897 Ω，比实测 3.034 Ω 高 28.44 %。


> The 0-D point is a NECESSARY condition (ideal wire, no occlusion, one temperature); the 3-D solve is the structure that would actually be built. 9b called it feasible, 9v calls it INFEASIBLE, and there is no contradiction: a necessary condition that passes while the sufficient one fails is the normal outcome. No physical parameter was changed to move either number.


**集总温度预测与三维场最高温度不是同一个量，不得互相替代：** phase9b 的 2855.8502 K 是 0-D 集总能量平衡（整根导体一个温度、解析面积、逃逸效率 η = 1、无自遮挡）；phase9v 的 3553.5928 K 是三维场的**峰值**。两者相差 697.7426 K，其中主要来自自遮挡（该结构 0–3 µm 净逃逸损失 22.67 %）与场的不均匀性。它们**不同精度、不同定义**，一个不能证明另一个错。


**没有为了让温度好看而改动任何物理参数。** 两次计算用的是同一份 `materials`、同一个 `spec`、同一个 100 V。差异全部来自上面四项。


## 4. `p9v-morph`：形状演化是演示，不是轨迹

**标签：`DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY`；逐帧标签：`DEMO / UNCONSTRAINED INTERPOLATION`**

| 项 | 值 |
|---|---|
| 起点 / 终点 | `initial_barrel` → `candidate_meander` |
| 端点体素数 | 2400 → 2175 |
| 端点复核 | **`PASS`** |
| 首帧 = 起点几何 | `sha256:60587d464545d045486464b8ce1d6169` |
| 末帧 = 终点几何 | `sha256:307911669fe8e14304c9e49acf644c66` |
| 逐帧体积范围 [mm³] | 270.7500 – 420.5000 |
| 中间帧相对端点最大超重 | +55.309% |
| 帧数 / 帧率 | 48 / 12 fps |
| 插值方法 | occupancy flow: A retreats along its own geodesic distance from the contact zone (t 0 -> 0.85) while B grows along its own (t 0.40 -> 1); overlap keeps every frame connected |
| 体积是否守恒 | **否** |
| 温度着色版本 | **NOT_AVAILABLE** |
| MP4 | `OK` |
| GIF | `OK` |


为什么体积不守恒：the morph is a visual interpolation, not a sequence of designs; forcing a constant cell count would require projecting every frame, which would turn an illustration into a claim about feasibility。


为什么没有温度着色版本：no per-frame field exists: a coupled solve per frame would be 48 unrelated physics problems, not a trajectory. Colouring the frames with an interpolated field would fabricate a result.


### 4.1 端点与逐帧体积的独立复核（`PASS`）

| 检查 | 结果 |
|---|---|
| 源结构重采样后体素数守恒 | `True` (2400 → 2400) |
| 源结构裁回原格后逐格相同 | `True` |
| 首帧体素数 = 源结构 | `True` |
| 目标结构重采样后体素数守恒 | `True` (2175 → 2175) |
| 目标结构裁回原格后逐格相同 | `True` |
| 末帧体素数 = 目标结构 | `True` |
| 每帧声明体积 = 体素数·h³ | `True` |
| 体积单调 | `False` |


逐帧真实离散体积（全部帧，`V = n_cells · h³`）：

| 帧 | t | 体素 | V [mm³] | vs 官方 | vs 起点 | vs 终点 | 连通块 | 端点 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 | 是 |
| 2 | 0.02 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 3 | 0.04 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 4 | 0.06 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 5 | 0.09 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 6 | 0.11 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 7 | 0.13 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 8 | 0.15 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 9 | 0.17 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 10 | 0.19 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 11 | 0.21 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 12 | 0.23 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 13 | 0.26 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 14 | 0.28 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 15 | 0.30 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 16 | 0.32 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 17 | 0.34 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 18 | 0.36 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 19 | 0.38 | 2400 | 300.00000 | +1.215% | +0.000% | +10.345% | 1 |  |
| 20 | 0.40 | 2680 | 335.00000 | +13.023% | +11.667% | +23.218% | 1 |  |
| 21 | 0.43 | 2270 | 283.75000 | -4.268% | -5.417% | +4.368% | 1 |  |
| 22 | 0.45 | 2635 | 329.37500 | +11.125% | +9.792% | +21.149% | 1 |  |
| 23 | 0.47 | 2734 | 341.75000 | +15.300% | +13.917% | +25.701% | 1 |  |
| 24 | 0.49 | 2798 | 349.75000 | +17.999% | +16.583% | +28.644% | 1 |  |
| 25 | 0.51 | 2863 | 357.87500 | +20.741% | +19.292% | +31.632% | 1 |  |
| 26 | 0.53 | 2895 | 361.87500 | +22.090% | +20.625% | +33.103% | 1 |  |
| 27 | 0.55 | 2927 | 365.87500 | +23.440% | +21.958% | +34.575% | 1 |  |
| 28 | 0.57 | 2991 | 373.87500 | +26.139% | +24.625% | +37.517% | 1 |  |
| 29 | 0.60 | 3023 | 377.87500 | +27.488% | +25.958% | +38.989% | 1 |  |
| 30 | 0.62 | 3087 | 385.87500 | +30.187% | +28.625% | +41.931% | 1 |  |
| 31 | 0.64 | 3119 | 389.87500 | +31.537% | +29.958% | +43.402% | 1 |  |
| 32 | 0.66 | 3151 | 393.87500 | +32.886% | +31.292% | +44.874% | 1 |  |
| 33 | 0.68 | 3215 | 401.87500 | +35.585% | +33.958% | +47.816% | 1 |  |
| 34 | 0.70 | 3247 | 405.87500 | +36.935% | +35.292% | +49.287% | 1 |  |
| 35 | 0.72 | 3311 | 413.87500 | +39.634% | +37.958% | +52.230% | 1 |  |
| 36 | 0.74 | 3336 | 417.00000 | +40.688% | +39.000% | +53.379% | 1 |  |
| 37 | 0.77 | 3353 | 419.12500 | +41.405% | +39.708% | +54.161% | 1 |  |
| 38 | 0.79 | 3362 | 420.25000 | +41.785% | +40.083% | +54.575% | 1 |  |
| 39 | 0.81 | 3363 | 420.37500 | +41.827% | +40.125% | +54.621% | 1 |  |
| 40 | 0.83 | 3364 | 420.50000 | +41.869% | +40.167% | +54.667% | 1 |  |
| 41 | 0.85 | 2166 | 270.75000 | -8.654% | -9.750% | -0.414% | 1 |  |
| 42 | 0.87 | 2167 | 270.87500 | -8.612% | -9.708% | -0.368% | 1 |  |
| 43 | 0.89 | 2169 | 271.12500 | -8.527% | -9.625% | -0.276% | 1 |  |
| 44 | 0.91 | 2170 | 271.25000 | -8.485% | -9.583% | -0.230% | 1 |  |
| 45 | 0.94 | 2171 | 271.37500 | -8.443% | -9.542% | -0.184% | 1 |  |
| 46 | 0.96 | 2173 | 271.62500 | -8.359% | -9.458% | -0.092% | 1 |  |
| 47 | 0.98 | 2174 | 271.75000 | -8.316% | -9.417% | -0.046% | 1 |  |
| 48 | 1.00 | 2175 | 271.87500 | -8.274% | -9.375% | +0.000% | 1 | 是 |


> 中间帧体积高于两端，因为插值在两个时间窗里同时搬运材料（A 退场 0 → 0.85，B 生长 0.40 → 1），重叠期两者共存。**中间帧不满足任何约束，也不声称满足**；它们既不是体积约束下的真实设计候选，也不是强化学习动作历史。


### 4.2 三种序列，三个标签

| 序列 | 标签 | 端点/步进是否真实 | 满足约束吗 |
|---|---|---|---|
| 几何插值演示（`p9v-morph`） | `DEMO / UNCONSTRAINED INTERPOLATION` | 端点是真实输入几何（已复核）；中间帧是插值 | **不满足，也不声称满足** |
| 构造诊断候选（`structures.json`） | `CONSTRUCTED DIAGNOSTIC` | 单点几何，真实求解 | 见 §2，全部 `INFEASIBLE` |
| 真实搜索历史（`p9s-history`） | `ACTUAL OPTIMIZATION HISTORY` | 每一帧都是搜索器实际产生并评价过的结构（含 rejected），零插值 | 当前 **`OK`**；12 帧 |



## 5. 真实搜索历史：`ACTUAL OPTIMIZATION HISTORY`

**状态：`OK`** · 12 帧

12 structures actually produced by the searcher animated (every history step, accepted and rejected, is a real evaluated design; none is interpolated)


源历史 `runs/search3d/history.json`（schema `naura.history/2`）由 `phase9s` 小规模真实搜索写入；每步带修改前后几何、动作、`accepted/rejected`、R/P/T_max、体积、连通、求解状态、hash、PDE 次数与累计成本。动画帧**零插值**，被拒绝的候选同样保留并标注。


### 5.1 给优化器准备的写入接口（已启用，现有真实数据）

`naura_topopt.visualization.history.DesignHistoryRecorder` 是唯一被认可的写入路径，schema `naura.history/2`。它强制记录的是**能证明这是证据**的字段：

| 字段 | 为什么必须 |
|---|---|
| `geometry_hash` / `geometry_before_hash` | 每一步设计修改前后的几何指纹；重复 hash 会被校验器拒绝 |
| `mask_npy` / `mask_before_npy` | 几何本体，帧由它渲染，不由 surrogate 生成 |
| `reward` | 优化器自己的打分 |
| `accepted_flag` | 被接受的是**提案**，不是步号；两者必须分开 |
| `solver_status` | 该设计真的被 PDE 解过没有 |
| `feasibility` | 上节七个状态的整体字典 |
| `best_feasible` | 只在 `overall_feasibility == FEASIBLE` 的步里取 reward 最大；一个不可行的最优迭代**不是**交付物 |


`p9v-history` 会校验：schema、`provenance.optimiser/run_id`、步号严格递增、`geometry_hash` 不重复、`best_feasible.geometry_hash` 必须在 `steps` 里。不合规就 `BLOCKED_INVALID_HISTORY` 并列出全部错误，不渲染。


> **`p9v-morph` 是演示，`p9s-history` 才是实际历史。**两者在文件名、manifest 字段、报告小节三处分开，不允许混用。


## 6. `p9v-fields`：每个结构的六类场视图

共 **69** 个图像产物：`OK` 57 个，占位 12 个（占位不是失败，是「该场不存在」的显式表达）。


### initial_barrel

| 面板 | 条件 | 状态 | 说明 |
|---|---|---|---|
| geometry | official | `OK` |  |
| joule_heat_cut | _diag300W | `OK` | y-slice index 8 |
| joule_heat_cut | official | `NO STEADY STATE SOLUTION` | no converged field to cut |
| potential_or_current | _diag300W | `OK` |  |
| potential_or_current | official | `OK` |  |
| radiation_metric | _diag300W | `OK` |  |
| radiation_metric | official | `DATA UNAVAILABLE` | no radiation artefact for these structures |
| temperature_cut | _diag300W | `OK` | y-slice index 8 |
| temperature_cut | official | `NO STEADY STATE SOLUTION` | no converged field to cut |
| temperature_surface | _diag300W | `OK` |  |
| temperature_surface | official | `NO STEADY STATE SOLUTION` | the coupled solve has no fixed point below the abort temperature; no field is invented |


### candidate_meander

| 面板 | 条件 | 状态 | 说明 |
|---|---|---|---|
| geometry | official | `OK` |  |
| joule_heat_cut | _diag300W | `OK` | y-slice index 14 |
| joule_heat_cut | official | `OK` | y-slice index 14 |
| potential_or_current | _diag300W | `OK` |  |
| potential_or_current | official | `OK` |  |
| radiation_metric | _diag300W | `OK` |  |
| radiation_metric | official | `OK` |  |
| temperature_cut | _diag300W | `OK` | y-slice index 14 |
| temperature_cut | official | `OK` | y-slice index 14 |
| temperature_surface | _diag300W | `OK` |  |
| temperature_surface | official | `OK` |  |


### candidate_compare_1

| 面板 | 条件 | 状态 | 说明 |
|---|---|---|---|
| geometry | official | `OK` |  |
| joule_heat_cut | _diag300W | `OK` | y-slice index 15 |
| joule_heat_cut | official | `NO STEADY STATE SOLUTION` | no converged field to cut |
| potential_or_current | _diag300W | `OK` |  |
| potential_or_current | official | `OK` |  |
| radiation_metric | _diag300W | `OK` |  |
| radiation_metric | official | `DATA UNAVAILABLE` | no radiation artefact for these structures |
| temperature_cut | _diag300W | `OK` | y-slice index 15 |
| temperature_cut | official | `NO STEADY STATE SOLUTION` | no converged field to cut |
| temperature_surface | _diag300W | `OK` |  |
| temperature_surface | official | `NO STEADY STATE SOLUTION` | the coupled solve has no fixed point below the abort temperature; no field is invented |


### candidate_compare_2

| 面板 | 条件 | 状态 | 说明 |
|---|---|---|---|
| geometry | official | `OK` |  |
| joule_heat_cut | _diag300W | `OK` | y-slice index 15 |
| joule_heat_cut | official | `NO STEADY STATE SOLUTION` | no converged field to cut |
| potential_or_current | _diag300W | `OK` |  |
| potential_or_current | official | `OK` |  |
| radiation_metric | _diag300W | `OK` |  |
| radiation_metric | official | `DATA UNAVAILABLE` | no radiation artefact for these structures |
| temperature_cut | _diag300W | `OK` | y-slice index 15 |
| temperature_cut | official | `NO STEADY STATE SOLUTION` | no converged field to cut |
| temperature_surface | _diag300W | `OK` |  |
| temperature_surface | official | `NO STEADY STATE SOLUTION` | the coupled solve has no fixed point below the abort temperature; no field is invented |


### all

| 面板 | 条件 | 状态 | 说明 |
|---|---|---|---|
| radiation_metric | diag300W (all) | `OK` |  |


### 6.1 渲染器自检（本次运行实测，不是声明）

| 检查项 | 结果 | 判据 |
|---|---|---|
| 表面四边形数 | 1360 | `solid_cylinder` @ 0.5 mm |
| 水密性 | `True`（未闭合边 0） | 每条边恰被 2 面共享 |
| 签名体积 [mm³] | 300.000000 | 应等于 体素数·h³ = 300.000000 |
| 体积误差 | 0.00e+00 | < 1e-12（浮点舍入） |
| 表面面积 [mm²] | 340.000 | 体素化面积，大于解析值属正常 |


> 体素表面必须**水密**：每条无向边恰被 2 个四边形共享；六面体表面的签名体积必须**逐位等于** `n_cells · h³`。任一不成立，颜色表就会把内部面当成表面画出来，温度场看起来会「透过」实体。


## 7. 两种工况的数值（不得混用）

**官方 100 V（`OFFICIAL 100 V DC`）**——功率是输出：

| 结构 | solver | P [W] | R [Ω] | T_max [K] | P(0–3 µm) [W] | 带内占比 | overall |
|---|---|---|---|---|---|---|---|
| `initial_barrel` | `OVER_TEMPERATURE` | — | — | — | — | — | `INFEASIBLE` |
| `candidate_meander` | `OK` | 3295.496 | 3.034 | 3553.5928 | 3152.765 | 0.96 | `INFEASIBLE` |
| `candidate_compare_1` | `OVER_TEMPERATURE` | — | — | — | — | — | `INFEASIBLE` |
| `candidate_compare_2` | `OVER_TEMPERATURE` | — | — | — | — | — | `INFEASIBLE` |


**诊断 300 W（`DIAGNOSTIC`）**——功率是输入：

| 结构 | solver | 等效电压 [V] | T_max [K] | P(0–3 µm) [W] | 带内占比 | 自遮挡损失 |
|---|---|---|---|---|---|---|
| `initial_barrel` | `OK` | 0.418 | 2913.8642 | 283.582 | 0.95 | 0.38% |
| `candidate_meander` | `OK` | 24.434 | 1936.1438 | 249.164 | 0.83 | 21.80% |
| `candidate_compare_1` | `OK` | 8.870 | 1917.9130 | 252.739 | 0.84 | 12.67% |
| `candidate_compare_2` | `OK` | 19.684 | 2315.5948 | 264.256 | 0.88 | 34.46% |


> 两张表**不能**互相比较：上面的功率由电阻决定，下面的功率是被施加的。300 W 一列只用于隔离几何与光谱效应，图上一律盖 `NOT AN OFFICIAL RESULT`。


## 8. 已知限制

1. **可视化解 0.5 mm 不是设计分辨率 0.1 mm。** 几何是二值体素，没有做任何平滑；阶梯就是阶梯。
2. **同一标称设计在 0.5 mm 与 0.1 mm 上体积差 ~10 %**（§2.2 表）。任何体积偏差必须注明网格；体积约束只认 0.1 mm 设计格。
3. **四个结构全部 `INFEASIBLE`**，其中三个是温度超限，一个（`initial_barrel`）同样超限。本轮没有找到可行的三维结构，也没有声称找到。
4. **`compare_1/2` 在 300 W 下的场是诊断场**，不能读成官方工况结果。
5. 电位图使用 300 K 的冷态解（`sigma(T)` 非线性，混用热态解会与图中标注矛盾）。
6. 电极以红色平面 + A/B 标签标注，对应求解器 `padA = +U/2`、`padB = -U/2` 的 Dirichlet 条件；**电极热传导边界未建模**（`P_electrode_conduction_status = UNVERIFIED_ELECTRODE_AREA`）。
7. 本页的「真实优化过程」来自 `phase9s` 小规模真实搜索（`ACTUAL OPTIMIZATION HISTORY`），不是 morph 插值；搜索仍未找到任何满足 100 V + 温度约束的候选。
8. **竖向明暗条带是二值体素的真实外观**：着色只用法线方向，±x 与 ±y 朝向的格子面因此交替出现两种亮度，看起来像凹槽。表面本身是闭合的（水密性自检见 §6.1），没有做任何法线插值或平滑。
9. `p9s-search` 只是小规模搜索（默认 8 步 × 2 候选）；正式 SAC 训练、大规模搜索与 COMSOL 高保真验证**均未执行**，由用户本人在 PowerShell 中启动。pytest 的合成 fixture 仍只落在临时目录并标 `TEST FIXTURE`。
10. **辐射绝对值仍未通过验证**：圆柱面 `BLOCKED_RADIATION_GEOMETRY`（四个栅格相位差 11.3 %），折返结构 `UNVERIFIED`（无独立基准）。因此 0–3 µm 的绝对值只能内部比较，不能对外宣称精度。


## 9. 复现

```powershell
cd .
$env:PYTHONPATH = "src"
python -m naura_topopt p9v-all                  # 全流程（实测 ~3 min）
python -m naura_topopt p9v-morph --frames 48    # 只做演化动画
python -m naura_topopt p9v-fields               # 只做场视图
python -m naura_topopt p9v-audit                # 只做一致性审计
python -m naura_topopt p9v-history              # 渲染真实搜索历史（若已运行 p9s-search）
python -m naura_topopt p9s-search --steps 8 --proposals 2 --seed 7  # 真实三维搜索
python -m naura_topopt p9s-history --fps 4      # ACTUAL OPTIMIZATION HISTORY 动画
python -m naura_topopt p9v-html                 # 只重建页面
```


产物：`runs/phase9v/`（图、视频、JSON）、`runs/phase9v/review.html`（离线页面）、`reports/phase9_visualization.md`（本文件）。


**没有启动任何强化学习训练**（`sac_authorised = false`，`UNTRAINED`）。
