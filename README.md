# NAURA-RL-TopOpt

公开快照包含源代码、配置、训练记录、设计掩码和 Godot 回放。模型权重、检查点及序列化缓存保存在 [GitHub Release](../../releases/tag/training-archive-v1)。将各个独立 ZIP 解压到项目根目录即可恢复原路径。校验值见 [清单](TRAINING_ASSETS.json)。

**基于强化学习与多物理场耦合的半导体温控部件智能拓扑优化系统**

> ⚠️ **所有内置几何、材料、边界与评分均为 `DEMO / NOT OFFICIAL`。**
> 官方评分细则状态：`OFFICIAL_SCORING_UNVERIFIED`（2026-07-02 曾调整，未核实最新版本）。
> 本项目为可运行科研工程，不是伪装成真实 COMSOL 结果的演示。

## 当前结论（2026-12-03 v11 复审）

**`v9_sac_s2` 暂停工程定型。** 0.1 mm、100 V 冷启动记录峰值为 3289.87 K，超过 3273.15 K 上限。0.1 mm 稳态仍在温度限值内。现有工程证据、实物差距和补充验证见 [v11 工程报告](reports/v11_final_report.md)与[结构复审](reports/v11_structure_review.md)。

## v6 交付入口（2026-11-30）

- 统一报告：`reports/latest_report.md`（最佳结构 +14.37% 真实 100 V 净 0–3 μm 功率，噪声下限 0.024%）。
- 最佳结构三维图：`runs/current/final_shape.png`；掩码与 checkpoint 同在 `runs/current/`。
- 复现：`E:\Apps\Python312\python.exe scripts\run_rl_experiments.py --config configs\train_v6_final.yaml --only v6_sac_rad_fb_s0`（其余两 seed 同理）。
- 详细状态与全部限制见 `PROJECT_STATUS.md` 顶部 v6 章节。

## v7 追加结论（2026-11-30）

- **几何合规**：官方题目从未许可 D8 外扩；v6 最佳结构 74.2% 体素在官方 D5 圆柱外、电极在盒角而非轴心 → +14.37% 属未核准假设下结果。见 `reports/v7_geometry_compliance.md`。
- **高精度复核**：补电极导热、温度相关完整瞬态、辐射网格收敛后，14.37% 增益稳定在 **14.23%–14.43%**（全为正）。见 `reports/v7_high_fidelity.md`。
- **冻结策略泛化**：冻结同一 checkpoint 跑 18 run，s1 起点 6 种子中 3 次可信增益、branch_stubs 起点 0 次 → **部分泛化**（训练族内稳定、跨族失败）。见 `reports/v7_generalization.md`。

## v8/v9/v10 历史交付入口

- **v8 固定电极**：全局 1 mm 中心轴端面圆盘，所有候选共用；固定电极下 v6-best 重评为 band1=240.92 W（原 +14.37% 变为 +14.82%）。见 `reports/v8_fixed_electrode.json`。
- **v9 性能极限**：多尺度拓扑动作（thicken/widen/open）突破 v6-best，全局最佳 band1=**693.50 W**（+187.85%），R=12.83 Ω，稳态 T_max=3135 K。SAC 3/3 突破，同预算随机搜索 3/3 零增益。
- **v10 历史筛选**。基于 0.2 mm 瞬态峰值 3142.8 K 曾推荐 `v9_sac_s2`。v11 的 0.1 mm 瞬态复审已撤回定型；693.50 W（v9_sac_s1）保留为历史最高稳态性能记录。见 `FINAL_CONCLUSION.md`。
- **最终交付物**：
  - `FINAL_CONCLUSION.md` — 最终研究结论与限制（封版）
  - `reports/latest_report.md` — 统一技术报告（§16 v10 最终工程定型）
  - `reports/final_result.json` — 统一最终数据与验证状态
  - `reports/v10_final_engineering.json` — 候选筛选 + 瞬态 + 细网格完整台账
  - `reports/v11_structure_review/final_shape.png` — v11 复审结构图与温度状态
  - `runs/current/best_shape.npy` / `best_model.pt` — 最终结构掩码与 checkpoint
  - `reports/final_physics_audit.json` — 物理守恒台账
  - `reports/final_algorithm_comparison.json` — 算法公平对照
  - `runs/current/final_shape.png` — 最终三维结构图
- **复现**：
  ```powershell
  $PY = 'E:\Apps\Python312\python.exe'
  & $PY scripts\run_rl_experiments.py --config configs\train_v9_optimization.yaml
  & $PY scripts\analyze_v9_optimization.py
  & $PY scripts\publish_v9.py
  & $PY scripts\verify_v9_final.py
  & $PY scripts\v10_transient_overshoot.py     # 瞬态过冲（无截断）
  & $PY scripts\v10_sensitivity.py             # 网格/辐射精度敏感性
  & $PY scripts\v10_hc_sensitivity.py          # 电极导热敏感性
  & $PY scripts\build_v6_report.py
  ```
- 运行环境：Python 3.12.10（`E:\Apps\Python312\python.exe`），详见 §2。

## v11 系统性研究升级（2026-12-03）

在 v10 历史筛选基础上，补充工程约束对照和同网格的冷启动复核。

- **解析物理先验**（`official3d/analytic.py`）：等体积圆丝 d_star≈0.40–0.60 mm，单层螺旋在 8 mm 包络内最大仅 250.1 mm³ < V0=294.5 mm³ → **单层螺旋几何容量硬限制**。
- **工业结构族**（`official3d/industrial_structures.py`）。已测样本出现体积不足、断连或短路。参数化实例的结果适用于已测试几何与项目假设。见 `reports/industrial_baseline.json`。
- **多物理扩展**（`official3d/mechanics3d.py` + materials 扩展 E/ν/αT）：温度均匀性 CV_T=0.427、热应力代理、蠕变风险、蒸发风险（全部 NOT_VERIFIED/RELATIVE，不虚构绝对寿命）。见 `reports/final_multiphysics.json`。
- **算法对照**。新旧 SAC 在 180 步、三种子对照中得到相同的 100 V 稳态复评几何。CMA-ES 和随机搜索的合法动作率均非零。见 `reports/v11_final_report.md`。
- **可视化交付**：`runs/current/geometry_viewer.html`（交互式 3D 剖切/电极/温度场）、`final_shape.png`、`geometry_details.png`、`physics_details.png`、`structure_comparison.png`、`best_shape.stl`。
- **当前报告**。`reports/v11_final_report.md`、`reports/v11_structure_review.md`。历史分析见 `reports/latest_report.md` §17。
- 历史结果（v6/v8/v9/v10）已冻结至 `archive_frozen/`。

---

## 1. 项目总体架构

```
技术路线：SAC 全局搜索 + SIMP/MMA 传统优化 + COMSOL 热-结构耦合 + 神经网络代理 + 高保真验证

src/naura_topopt/
├── cli.py / commands.py     统一 CLI（64 个命令，全部 --help）
├── config.py                pydantic v2 全参数化配置，YAML 可覆盖
├── geometry/                2D DEMO 几何 v1 + v2（顶置冷板/热源恒实体/设计域相邻）
├── physics/                 稳态热传导 FV 求解器 + 指标 + 伴随梯度 + 网格/机理/目标审计
├── topology/                SIMP + 真正的 MMA（CCSA 对偶）+ 滤波 + 投影 + BESO + v2 基准
├── rl/                      RBF 低维参数化 + Gymnasium 环境 + SAC 入口
├── comsol/                  统一后端接口 + 安装/许可检测（本机 BLOCKED）
├── surrogate/               PyTorch MLP 集成 + 分组数据 + 主动学习
├── hybrid/                  RL→筛选→MMA→COMSOL 混合管线与可追溯
├── benchmark/               6 方法公平对照（相同工况/预算/种子）
├── official3d/              官方赛题三维物理基座（体素/电场/辐射/耦合/审计/导出）
├── visualization/           学术绘图 + 三维渲染器（render_3d / morph / field_views / phase9v）
├── export/                  STL/NPZ/质量报告 + Markdown/HTML 报告
└── validation/              PASS/FAIL 机器可读验证套件
```

设计原则：
- **端到端可运行**：P0 Python-only DEMO 无需 COMSOL 即可跑完整算法链。
- **诚实标记**：功能缺失标 `PARTIAL`/`BLOCKED`；不编造实验数据。
- **可复现**：全部参数在 YAML；支持 seed、checkpoint、预算上限、实时日志。

## 2. 环境与依赖

实测环境（2026-11-24 更新）：

| 项目 | 实测值 |
|---|---|
| 操作系统 | Windows 11 Pro 64 位 (build 26200) |
| Python | 系统 `E:\Apps\Python312\python.exe` = 3.12.10（PowerShell 中 `python` 指向它）；WorkBuddy 自带 3.13.14 **不含 torch**，不要用它跑训练。兼容 3.10+ |
| CPU | Intel Core Ultra 7 270K Plus，24 核 |
| 内存 | 63.4 GB |
| GPU | NVIDIA RTX 5070 Ti 16 GB，驱动 CUDA 13.1 |
| PyTorch | **2.11.0+cu128 已安装**，`torch.cuda.is_available() = True`，设备名 `NVIDIA GeForce RTX 5070 Ti`（见 `docs/RL_SETUP.md`） |
| Stable-Baselines3 | 2.9.2（仅作对照；本项目 SAC 为自写实现，见 `official_rl/sac_core.py`） |
| gymnasium | 1.4.0 |
| COMSOL | **6.0 已安装**于 `E:\Apps\comsol\COMSOL60`，含 license.dat 与内置 JRE；**MPh 未安装** → 接口 `BLOCKED`；检测到非标准补丁目录 → 授权 `UNVERIFIED`（不修改/不绕过） |

> 在本机 PowerShell 中请务必使用系统 Python（`python` 即 3.12），不要用 WorkBuddy 自带的 3.13 解释器运行本项目。

安装（PowerShell）：

```powershell
# 在项目根目录 . 执行
python -m pip install -e .            # 核心（Python-only DEMO）

# torch / SB3 请按专门文档安装（含 RTX 5070 Ti 的 cu128 方案、CPU 回退、离线方案）
# 详见 docs/RL_SETUP.md
```

离线安装见 `docs/OFFLINE_INSTALL.md`。核心模块**不强制** COMSOL / torch。

### 第二阶段新增能力（物理可信度）

- **统一评价协议** `physics/evaluation.py`：所有算法（SIMP/MMA、CMA-ES、SAC、混合、原设计）在固定 `p_eval=p_k`、`beta_eval=projection_beta` 下评价，消除历史 11 K vs 43 K 不一致。每个最终候选同时给出：优化目标 / 连续场统一评价 / 二值实体统一评价（真实 PDE 重解）/ 体积分数 / 约束状态。详见 `reports/objective_consistency.md`。
- **热–结构 FEM** `physics/mechanics.py`：2D CST 线弹性、热膨胀、平面应力/应变、von Mises、位移、平衡残差，5 项物理验证通过（见 `reports/physics_validation.md`）。未做高保真对照前，应力结果标记 DEMO，`THERMAL_ONLY` 不满足最终可行。
- **公平基准** `benchmark/runner.py`：全 PDE 计数（含 MMA 内部）、SAC checkpoint 策略、多热负载工况（训练 vs 未见）、多种子均值/标准差、泛化差距、统一可行性。代理候选不计入高保真通过。
- **COMSOL 整改**：`comsol_models/scripts/verify_comsol_integration.py` 提供 8 步验证清单；授权状态 `UNVERIFIED`、接口 `BLOCKED`（见 `reports/comsol_integration.md`）。

### 第三阶段新增能力（实体质量 + 真实 RL 准备）

- **二值实体质量优化** `topology/binary_study.py` + CLI `binary-study`：分析中间密度比例/空间分布；扫描 Heaviside beta、阈值、惩罚延续策略；二值化后做体积保持邻域投票 + 连通性修复 + 二值域局部交换 + 短 MMA 重启；对 Original/Continuous/Binary/Repaired 四个设计**全部真实重解热传导 + DEMO 热应力**。实测连续 31.345 K → 二值 54.159 K（损失 22.814 K），修复后 54.095 K。核心结论：**连续密度含 `rho^p` 弱桥接，不得作为可制造收益**；见 `reports/binary_structure_loss.md` 与投影敏感性曲线。
- **MMA 身份核验** `topology/mma_verification.py` + CLI `mma-check`：证明当前实现是**单侧固定渐近线 CCSA 变体而非标准 MMA**（一阶一致性误差 <3e-10；3 个独立基准 + SciPy SLSQP 对照，可行/有界）；新增独立双侧参考 MMA 仅作验证 oracle，不改生产行为；见 `reports/mma_correctness.md`。
- **SAC 真实训练准备** `scripts/verify_rl_readiness.py`：CUDA 不可用诚实标 `PARTIAL`、GPU 策略网络 device 校验、checkpoint 存读、loss 曲线 CSV/PNG 产出；无 torch 时 `BLOCKED` 退出码 3，不伪造；见 `reports/rl_readiness.md`、`docs/RL_SETUP.md`。
- **基准诚信隔离** `benchmark/runner.py`：无 checkpoint 时 SAC / SAC+MMA 标 `UNTRAINED` 并 SKIP，**Random Search 独立成基线**，不再用随机搜索冒充 SAC；全 PDE 计数含训练预算/局部优化/最终重解，成本未知标 `null`；见 `runs/benchmark_*/benchmark_summary.json`。

### 第四阶段新增能力（面向可制造实体的优化与公平训练链路）

- **严格实体基准** `topology/baseline.py` + CLI `baseline`：Full Solid / Volume-Matched / Original 三类基准以同一评价器真实 0/1 重解，记录 RMSE/std/极差/应力/位移/体分/可行性/PDE 次数；明确禁止跨材料体积排名。
- **鲁棒 SIMP** `topology/robust.py` + CLI `robust-simp`：同一设计场三阈值投影（eroded/dilated/intermediate），`J_robust=max` 活跃分支梯度 + 中心差分核对；体积约束施加在最大分支；二值实体统一评价。
- **BESO / 双向离散搜索** `topology/beso.py` + CLI `beso`：热伴随灵敏度驱动的成对增删、体积严格守恒、连通性保护、真实 PDE 重解、保存/恢复；**准确标记为 BESO-inspired Bidirectional Discrete Search**，不冒充经典刚度 BESO。
- **实体 RL 环境** `rl/solid_env.py`：动作→滤波→投影→固定区修正→体积修复→二值化→连通性→真实 PDE；奖励来自二值实体性能改善；机械 `UNKNOWN` 不自动 PASS；train/validation/unseen 工况冻结；归一化可存读。
- **实体混合系统** `hybrid/solid_pipeline.py`：`hybrid --solid`；无 checkpoint 时 SAC 轨道 `UNTRAINED/BLOCKED`，Random Search + 相同离散局部优化独立运行，分阶段收益/PDE 成本归因，无 COMSOL 标 `DEMO_FEM_ONLY`。
- **公平基准增强** `benchmark/runner.py`：14 方法、训练/未见负载/未见热源位置/未见换热四类工况、统一二值评价、分段 PDE 计数、训练成本摊销表。低成本实测 56 runs：BESO 训练 RMSE 43.13 K（SIMP+Binary 43.44 K），SAC 三轨全 UNTRAINED；见 `reports/benchmark_fairness.md`。
- 新增图表生成器 `visualization/phase4_figures.py`（12 类图，缺数据显式 DATA UNAVAILABLE，未训练 SAC 无伪造曲线）。

### 第五阶段新增能力（优化有效性审计与高质量实体搜索）

> **⚠️ 本阶段结论已在第六阶段作废。** 当时报告"Original 是当前 DEMO 几何下最优可行二值实体"（RMSE 33.40 K，体分 0.1111）。第六阶段查明其成因为两处缺陷叠加：① 顶面对流边界因 `np.flatnonzero` 索引错误**从未生效**；② v1 几何的 3.2 mm 固定环在粗网格下被打成不连通碎片。修复后 Original 在 v2 模型上被优化结构击败 64.33 K。本节保留作为历史记录与 bug 溯源，**不要引用其结论**；见下文第六阶段与 `reports/phase6_delivery.md`。

- **物理审计** `physics/diagnostics.py` + CLI `audit`：目标分解（mean/std/bias/RMSE）、评估面归属、密度扫描、梯度符号、target 可达性、连续/二值目标冲突；输出 `runs/audit_*/physics_audit.json`；见 `reports/baseline_dominance_audit.md`、`reports/objective_physics_analysis.md`。
- **多起点实体搜索** `topology/solid_search.py` + CLI `multistart`：Original/SIMP/Random/HeatPath/RBF 五类起点、`--volume-mode cap`（B 类体分上限增删）/`fixed`（A 类等体分布局）、伴随灵敏度、连通性、停滞检测、最优可行保留、收益归因；见 `reports/multistart_binary_optimization.md`。
- **SAC 环境修复与验收** `rl/solid_env.py` + `scripts/verify_solid_env.py`：修复 J_reference 用真实 Original 二值（非虚高连续场）、支持 `start=original` 与可变体分、保留 episode 最优可行结构；验收 7/7 PASS（无训练）。
- **Volume-Matched 命名修复**：benchmark 中原与 Original 同构造，现匹配优化二值体分 0.28，口径明确。
- **公平对照** `reports/phase5_comparison.md`：A 类（同体分布局，BESO 最优）与 B 类（同上限完整设计，Original 最优）分开排名，不混排。

### 第六阶段新增能力（物理目标重构与拓扑优化可行性验证）

> **核心结论（DEMO）**：修掉对流边界 bug 并重建物理模型后，**首次出现"优化显著优于 Original"**——v2 模型上 Original 365.31 K → 最优 300.99 K（**−64.33 K / −17.6%**），2× 网格细化（121×85）后前四名顺序不变。但同时诚实报告：**95% 的收益来自"有没有一条连通通路"，仅 5% 来自"通路怎么摆"**；最优结构与零次 PDE 的 4 鳍启发式打平（差 0.0006 K）。因此**当前模型不建议直接投产 RL**，需先构造布局自由度真实存在的 v3 问题（判据 C1–C5 见 `reports/phase6_delivery.md` §0 Q4）。

- **对流边界修复（决定性 bug）** `physics/heat.py`：`top = np.flatnonzero(idx[-1,:])` 返回切片内偏移（0…nx−1 = 第 0 行 Dirichlet 行），使 `h·A·(T−T∞)≡0`，**阶段 1–5 全部结果等价于对流关闭**。改为 `idx[-1,:].ravel()`；保留 `physics.legacy_convection_row0` 回溯开关；双向回归测试钉住旧结论成因。
- **热学求解器扩展** `physics/heat.py`：可注入 `dirichlet_idx/val` 与 `source_weight`；**面积加权体热源**（`sum(q)=q'''·A_rect·t`，各网格恒为 0.137143 W）；新增 `edge_fluxes` / `node_outflow` / `energy_balance` / `vertical|horizontal_flux_profile`（未消元边算子核对守恒，相对不平衡 ≤6e−10）；`objective(kind="mean"/"max")`。
- **嵌套网格族与收敛审计** `physics/mesh_study.py` + CLI `mesh-study`：`nx-1` 为 20 倍数、`ny-1` 为 14 倍数 → 21×15/41×29/61×43/81×57/121×85/161×113，粗节点是细节点子集；A0–A3 四步消融定位主因；v2 收敛阶 q=0.91、T∞=369.1 K；见 `reports/phase6_mesh_convergence.md`。
- **传热机理审计** `physics/thermal_audit.py` + CLI `thermal-audit`：边界条件归属、热收支、竖直/水平热流剖面、串联热阻分段分解、`k_void` 极限扫描（5 个数量级证明 `R_th ∝ 1/k_void` → **void 是低导热且是主热阻，不是绝热**）；见 `reports/phase6_thermal_mechanism.md`。
- **目标函数可行性** `physics/objective_study.py` + CLI `objective-study`：三目标（`rmse`/`std`/`mean`）的体积扫描、target 响应、梯度符号审计、约束语义审计、**布局余量 vs 材料对比度研究**（对比度 100/300/900 × 1/2/3/4/6 鳍）；单一目标映射 `physics/metrics.py::objective_from_metrics()`；见 `reports/phase6_objective_feasibility.md`。
- **v2 物理模型** `geometry/demo_2d_v2.py` + `configs/demo_2d_v2.yaml`：顶置冷板 Dirichlet、对流关闭、热源恒为实体（`source_in_design=0`）、设计域与源/冷板逐行相邻、最薄特征 ≥3 单元；`describe_geometry()` 输出几何不变量审计。
- **统一基准** `topology/v2_bench.py` + CLI `v2-bench`：8 方法（Original / Uniform-Grey / Fins-4 / SIMP-MMA / BESO×2 / MultiStart / VolMatched-Random）同预算同口径、全场 cap 显式换算、`trim_to_cap`/`fit_fins` 确定性裁剪、2× 网格细化核对；见 `reports/phase6_v2_benchmark.md`。
- 新增图表生成器 `visualization/phase6_figures.py` + `scripts/render_phase6.py`（8 张图，纯从 runs 产物重绘，不重算 PDE）。
- 复现脚本：`scripts/phase6_commands.ps1`。

### 第七阶段新增能力（物理场景重构、可靠基准与 RL 准入验证）

> **核心结论（DEMO）**：重建出不覆盖 v2、物理可审计的 **v3 双 die 场景**（15 项审计全 PASS），
> 并在 4 级嵌套网格上把差值误差棒压到 `0.0091 K`。结果是：**布局收益真实存在，但很小**——
> 最强优化器 `5.0584 K` vs 零次 PDE 的阶梯板规则 `5.4426 K`，**收益 0.383 K（7.1 %）**，
> 是误差棒的 42 倍（`RESOLVED`）；收益中 **90 % 可由几何规则解释**，真正的拓扑布局只占 10 %。
> **C1–C5 准入：C1 PASS，C2/C3/C4/C5 FAIL → 不授权启动 SAC。**
> 详见 `reports/phase8_delivery.md`、`reports/phase8_rl_admission.md`（历史：`reports/phase7_delivery.md`）。

- **v3 物理场景** `geometry/demo_2d_v3.py` + `configs/demo_2d_v3.yaml`：4 mm 设计晶格（31×21 节点）上定义 2 颗独立 die（各 0.75 W，0.9375 W/cm²）、右侧全高 Dirichlet 冷墙、必须保留的底板、隔离沟/爬电隔离墙/凸台/线槽/装配间隙等**不可填充障碍区**、die 顶面工作表面；`k_void = 0.2 W/(m·K)` 明确为**静止空气而非真空**，`k_ratio = 900` 与第六阶段一致（**未为放大收益而调整**）。
- **物理可审计性** `physics/physical_checks.py` + `physics/audit_v3.py` + CLI `v3-audit`：用**与 v2 相同的尺子**跑 P1–P8，再加 V1–V7，共 15 项（含"每级网格逐位复制晶格掩膜""离散面积 O(h) 周长偏差披露"）。
- **v2 冻结** `topology/freeze_v2.py` + CLI `freeze-v2`：配置/掩膜/材料/负载/边界/求解器/网格/各方法结构/日志/逐文件哈希写入只读目录，v3 不得覆盖。冻结诊断揭示 v2 两项真实缺陷：**对流零换热**、**注入功率随网格漂移 36 %**。
- **四级嵌套网格收敛** `physics/mesh_v3.py` + CLI `v3-mesh`：31×21 / 61×41 / 121×81 / 241×161 全部为晶格精确整数细化（无插值/无阈值）；Richardson `T(h)=T∞+a·h^q`；**双误差棒**（跨形状大差异 `0.098 K`，同体分近形 `0.0091 K`）；排序四级一致。
- **19 方法强基准** `topology/bench_v3.py` + CLI `v3-bench`：14 条**纯几何规则**（0 PDE，全部在 1 mm 评价网格上重评）+ Full-Solid 参考 + SIMP-MMA / Robust-SIMP / BESO / MultiStart-BESO / CMA-ES(RBF) + 同体分随机；搜索 2 mm、出表 1 mm；区分 `cap`（体分上限）与 `fixed`（固定体分）两类实验。
- **收益分解** `topology/layout_v3.py` + CLI `v3-layout`：连通性 / 通路数量 / 路径宽度长度 / 规则形状 / 真正拓扑 五级等体积阶梯 + **顺序无关的连通块消融** + 体分归因 + `gain_to_uncertainty_ratio`。
- **多工况稳定性** `topology/conditions_v3.py` + CLI `v3-conditions`：功率比 0.25–4.0 交叉评价矩阵、最优布局 Hamming 距离、离散灵敏度近零占比（**78.8 % 节点低于最大值 1 %**）。
- **RL 准入闸门** `rl/admission_v3.py` + CLI `v3-admission`：C1–C5 逐条 PASS/FAIL + 动作空间表达力 + 奖励来源 + 训练/评价一致性；**从不启动训练**。
- 图表 `visualization/phase7_figures.py` + `scripts/render_phase7.py`（12 张，纯从 runs 产物重绘）；复现脚本 `scripts/phase7_commands.ps1`（10 段，PARSE_OK）。

### 第八阶段新增能力（多工况拓扑、鲁棒设计、RL 价值复评）

- **v4 物理场景** `geometry/demo_2d_v4.py` + `physics/model_v4.py`：3 die 槽、**双可切换 Robin 冷板**（`g_total = h·A`，`Σg` 网格恒等）、隔离缝、镜像障碍组、晶格场设计表示。**全模型零 Dirichlet 钉点**，冷源强度是真正的参数。
- **18 项物理审计** `physics/audit_v4.py` + CLI `v4-audit`：P1–P8（第七阶段同一把尺子）+ W1–W10（冷却接口存在性、功率积分、A/B/C 族分离、每工况分壁能量收支、`h·A` 网格不变、嵌套复制、**左右不对称量化披露**、设计域卫生、`R_th ≡ J/Q`、热量确实从壁面离开）。当前 **18/18 PASS**。
- **冻结工况族** `physics/cases_v4.py` + CLI `v4-cases`：15 个工况（A 族 8 位置 / B 族 3 功率 / C 族 4 冷源），`check_families()` 代码强制三族分离，`train 7 / val 3 / test_id 2 / test_ood 3`，重复 ID 即抛错。
- **单工况六方法对比** `topology/caseopt_v4.py` + CLI `v4-caseopt`：0-PDE 规则族、SIMP-MMA、Robust-SIMP、BESO、MultiStart-BESO、CMA-ES-RBF、同体分随机、参考解；**9 方法 × 15 工况，各 554 PDE**。
- **拓扑差异定量** `topology/topo_diff_v4.py` + CLI `v4-cross`：`J[i][j]` 交叉性能矩阵、遗憾矩阵、IoU、材料差异、BFS 通路统计、**成对差值不确定度与 RESOLVED/INCONCLUSIVE 判定**。
- **多工况鲁棒优化** `topology/robust_v4.py` + CLI `v4-robust`：`mean / max / norm_mean / norm_max / constrained` 五种聚合，同一二值布局在**所有**工况下独立求解并独立判约束；灵敏度圆锥滤波 + 成对单点交换。
- **四级网格 + 成对误差** `physics/mesh_v4.py` + CLI `v4-mesh`：30/60/120/240 cells，差值用**差值自身**的 Richardson 残差作误差棒。
- **RL 准入复评** `rl/admission_v4.py` + CLI `v4-admission`：C1–C5 **全部尺度无关**（比值/分数/时间），加任务书列出的八项价值检查 → 判定 `RL UNNECESSARY`，`sac_authorised = false`，**从不启动训练**。
- 图表与报告 `visualization/phase8_figures.py` + `phase8_report.py` + CLI `render-phase8`（11 张图 + 6 份报告，全部从 `runs/phase8/*.json` 读出）；复现脚本 `scripts/phase8_commands.ps1`（11 段，PARSE_OK）。

> ⚠️ **v4 已降级为独立 DEMO。** 自第九阶段起，v4（二维多热源双冷板）**不再是本赛题的物理模型**，
> 只作为算法 / 接口 / 测试的练兵场保留，文件与运行产物均未被覆盖。
> 正式赛题物理模型见下节 `official3d/`（三维、纯钨 D5×H15、100 V DC）。

### 第九阶段新增能力（官方赛题三维电–热–辐射物理基座）

> **这是第一次以官方题目本身为对象的物理建模**：纯钨圆柱坯料 D5 mm × H15 mm、
> 电极 A/B 在两端面、施加 100 V 直流、体积严格相等、稳态与瞬态温度均须 < 3000 °C、
> 必须连通、输出 STEP + STL、设计分辨率 0.1 mm。
>
> **三条硬结论（全部可复算）**：
> 1. **100 V 在实心坯料上不存在低于 3273 K 的稳态解**：等温 100 V 焦耳功率 `2.463e8 W`，
>    而 3273 K 全表面辐射容量只有 `509.2 W`，**差 28 531 倍** → `INFEASIBLE_BY_ORDERS_OF_MAGNITUDE`。
>    官方 100 V **未被修改**；需要平衡时端电压须降到 `0.592 V`。
> 2. **提高电阻的唯一杠杆是路径长度**：固定体积下 `R = ρL²/V`。要达到 19.6 Ω 需 `2.53 m` 路径、
>    168.9 道折叠，平面间距 `47 µm` **小于 2 个设计体素** → 平面蛇形路线在 0.1 mm 下不成立。
> 3. **寿命不敢宣布**：官方印 `B = −1.023e5 K`，但只有 `+1.023e5 K` 能复现官方图 1；
>    两者差 `1e30` 量级。状态 `EVAP_SIGN_UNRESOLVED`、`LIFETIME_DEFINITION_AMBIGUOUS`。
>
> **SAC 仍为 `UNTRAINED`，且不满足启动条件**（理由见 `reports/phase9_design_space.md`）。

- **P0 冻结官方问题** `official3d/spec.py` + CLI `p9-spec`：官方量逐条附原文；8 项 `UNVERIFIED`
  登记表（100 V 电路条件 / 外形可扩展范围 / 蒸发 B 符号 / 2026-07-02 评分修订 / 寿命判定方法 /
  电极面积 / 均匀性定义 / 迭代定义）。`configs/official3d.yaml` 只允许**原样重述**官方值，
  改一个数即抛错（`allow_official_override` 仅限写入档的敏感性研究）。
- **P1 真实三维自由拓扑几何** `official3d/voxel.py` + CLI `p9-geom`：0.1 mm 设计格上体积是
  **整数判据** `n_cells == 296400`；`match_cell_count()` 把任何公式化外形**整数投影**到该判据
  （不是缩放形状）；求解网格为设计格的**整数粗化**（majority，保持二值），粗化时 `fixed`/`designable`
  掩膜同步重采样。电极盘永为固定单元 → 官方「电极相对位置不变」的几何实现。
- **P2 三维电流与欧姆热** `official3d/electric.py` + CLI `p9-electric`：`∇·(σ∇V)=0`、
  `Q=σ|∇V|²` 面式守恒装配；**三个电阻参照量分开报**（离散解析 / 一维串联 / 三维 FV）。
  实测：离散解析误差 ≤ `5e-14`，电流守恒 `3.8e-16`，焦耳平衡 `1.6e-14`。
- **P3 三维热传导与表面辐射** `official3d/thermal.py` + `radiation.py` + CLI `p9-radiation/p9-thermal`：
  两波段发射率（0–3 µm ε=0.35，其余 0.15，Planck 分数级数解）；余弦加权射线投射 + DDA 体素遍历
  求视角因子，互易性对称化；**近场截断 2 个单元**消除阶梯非物理自视；屏蔽层测试把互视压到 `0`。
  稳态能量不守恒约 `1e-6`，灰体解析 `1e-7`，瞬态热容首步 `2e-9`。
- **P4 蒸发与寿命审计** `official3d/evaporate.py` + CLI `p9-evaporation`：两变体并列 + 图 1 对照 +
  三种 `L_i` 候选区间 + 200/500 µm 起伏单胞（起伏互视与面积比）。**不宣布寿命**。
- **P5 三维可信度验收** `official3d/verify.py` + CLI `p9-verify`：44 项检查，
  当前 **PASS 35 / INFO 9 / FAIL 0 / BLOCKED 0 → gate PASS**。INFO 均带原因说明；
  其中 V5b–V5e 用两条独立求解路径在 `U=sqrt(P·R(T_op))` 不动点互校（P 差 0.8%、T 差 0.25%），
  并把官方 100 V 真的送进耦合循环、如实收敛到 `OVER_TEMPERATURE`。
- **P6 统一评价与 RL 准备** `official3d/evaluate.py` + CLI `p9-eval`：八项官方指标 + 计算成本；
  体积守恒形状族（桶形 `r=R√(1+a cos)`，`∫r²dz=R²H` 对任意 `a` 成立且电阻有闭式）。
- **P7 交付** `official3d/export3d.py` + `figures9.py` + `phase9_report.py` + CLI `p9-export/p9-render`：
  二进制 STL；**STEP 为 `STEP_BLOCKED`**（本机无 B-rep 内核，拒绝把 STL 改名交差）；
  13 张图 + 6 份报告，全部从 `runs/phase9/*.json` 读出，无手工数字。
- 复现脚本 `scripts/phase9_commands.ps1`（11 段 + 第九阶段补充段 `-B9`，PARSE_OK）；
  单测 `tests/unit/test_phase9.py`（30 项，含"拒绝篡改官方值 / 拒绝假装 STEP / 拒绝宣布寿命"三类负向测试）
  与 `tests/unit/test_phase9b.py`（22 项）。

### 第九阶段补充：可行性 / 有效辐射目标 / 体积 专项复审（`phase9b`）

> 这一轮**没有新增物理模型、没有训练、没有 COMSOL**。它是把既有模型的四件事查清楚：
> **单位、体积、目标函数、可行性**。四份新报告全部从 `runs/phase9b/*.json` 生成。
>
> **两条被撤回的旧结论**：
> 1. ~~"几何无法改善有效辐射"~~ → 该结论只对**固定功率**实验成立（能量守恒把
>    `P_radiation_all` 钉在 300 W）。固定电压下功率是**输出**，`R` 改变即 `P` 改变。
>    正确表述见 `reports/phase9_radiation_objective_audit.md` §3。
> 2. ~~"40 项验收"~~ → 实为 **44 项**（`p9-verify` 描述已修正）。

- **A1 严格功率分解** `official3d/audit.py` + CLI `p9b-power`：
  `P_electric = P_radiation_all + P_electrode_conduction + dU/dt + P_other` 逐项统计。
  300 W 对照实测：四结构 `P_radiation_all = 300.0 W`，`P(0–3 µm) = 283.6/282.8/283.1/282.5 W`，
  `band1_share = 0.945/0.943/0.944/0.942`，`P_other`（未建模通道）`1.6e-3…5.8e-3 W`。
  **电极导热上界 `10 455 W`**，状态 `UNVERIFIED_ELECTRODE_AREA`、模型值 0 ——
  这是边界条件选择，不是残差。300 W 一律标 `DIAGNOSTIC_NOT_OFFICIAL`。
- **A4 欧姆热单位** `electric.W_PER_CELL / W_PER_M3` + 热学入口断言 + CLI `p9b-unit`：
  `ElectricSolution.q_joule` 是 **W/格**，`OperatingPoint.q_joule` 是 **W/m³**；
  `thermal.solve_steady/solve_transient` 带 `q_unit` 并在入口拒绝 `W_PER_CELL`。
  6 项检查全 PASS，含**积分守恒**：`sum(q_vol)·h³ = P_el`（误差 `−2.95e-16`）与
  **错误路径必须不匹配**（`sum(q_vol)·1` 偏差 `+8.0e9`，正好是 `1/h³`）。
- **B 四层体积台账** CLI `p9b-volume`：解析 `294.5243 mm³` / 设计格 `296.400`
  （`+0.637%`）/ 求解格 `300.000`（`+1.859%`）/ STL 签名体积 `296.4000` 与 `300.0000`
  （散度定理 `V=⅙Σv₀·(v₁×v₂)`，水密、`0` 条坏边）。导出 STL 的**朝向 bug 已修**
  （原本法线朝内、签名体积为负）。
- **A3+C 自遮挡与面积模型** CLI `p9b-radiation`：`raw` 在轴向平面精确（`+0%`）但曲面
  `+25.7%`；`subcell` 曲面平均准确（`−0.2%`）但**相位敏感（0.5 mm 处 11.3%）**；
  `coarea` 相位稳定（`2.5%`）但整体低估 `12%`。四结构凸体自视 `0.83–1.23%`，
  逃逸效率 `0.9963–0.9978`。**结论 `BLOCKED_RADIATION_GEOMETRY`**：
  在面积估计器相位敏感之前，不得把自遮挡模型当作 RL 奖励。
- **P1 100 V 可行性窗口** `official3d/feasibility.py` + CLI `p9b-feasibility`：
  `R = ρL²/V`、`P = U²/R`、临界长度 `L_min`（对 `η` 只按 `η^−0.4` 敏感）。
  实测折叠因子 `0.8889`、逃逸效率 `0.9164`（4 道 × 3 层、`w=0.5/p=0.75 mm`）。
  **设计点 `w=0.5 mm`：路径 `1.178 m`、`R=3.774 Ω`、`P@100V=2 650 W`、`T_eq=2 583 °C`
  （< 3000 °C，可行）**；`w=0.4 mm → 1 920 °C`；`w=0.6 mm → 3 287 °C`（不可行）。
  **可行域是一条窄带**，且该设计点 `NOT_SOLVED_AS_3D_FIELD`（需要 0.5 mm 线宽 + 0.3 mm 间隙，
  只有 0.1 mm 设计格能表达；全域 0.1 mm 辐射解不可达）。
  **不得把必要条件通过当作可制造结构。**
- **P2 双目标对照** CLI `p9b-dual`：同四个结构，固定功率与官方 100 V 分两张表。
  100 V 下四个形状全部 `OVER_TEMPERATURE` —— 但 `T_max` 已改为 `null`（电阻率反馈在
  8000 K 中止温度下**没有不动点**，最后一轮迭代温度不是温度），只保留
  `U²/R(300 K) = 1.2e8…2.5e8 W` 这一有意义的量。
- **P4 多分辨率排序** CLI `p9b-mesh`：`P(0–3 µm)` 排序在 0.5/0.25/0.2 mm 的**公共结构**上一致；
  **`T_max` 排序在 0.2 mm 上翻转**（`barrel_a−0.5` 升到第一）→ 粗网格不能给温度排序。
- **P6 四份专项报告**：`phase9_feasibility_review.md` / `phase9_radiation_objective_audit.md` /
  `phase9_volume_consistency.md` / `phase9_rl_admission_recheck.md`。

### 第九阶段可视化：三维结构 / 场 / 离页面（`phase9v`）

> 这一轮**没有新增物理、没有优化、没有训练**。它只做一件事：把 phase9 / phase9b 已经解出来的
> 结构画出来，并且**画不出来的地方留占位**。六条 CLI：`p9v-morph` / `p9v-history` /
> `p9v-fields` / `p9v-audit` / `p9v-html` / `p9v-all`。

> **`p9v-morph` 是演示，`p9v-history` 才是实际历史。**
> `p9v-morph` 在 `initial_barrel` 与某个候选之间做形状插值，**求解器从未从 A 走到 B**，
> 每帧都盖 `DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY`；manifest 里
> `is_true_optimization_trajectory: false`。`p9v-history` 只画被求解器真正接受过的设计序列，
> 当前**没有任何真实历史**，因此返回 `BLOCKED_NO_REAL_HISTORY` 且**不产出视频**。
> **不得把 morph 说成优化轨迹。**

- **渲染内核** `visualization/render_3d.py`：无 pyvista/trimesh 依赖，纯 `matplotlib`
  `Poly3DCollection` + NumPy。体素表面提取在**整数格点**上合并角点，六方向邻居掩膜相与得到
  暴露面。两条不变量每次运行都自检并写进报告：
  **水密**（每条无向边恰被 2 个四边形共享）与**签名体积 `⅙Σv₀·(v₁×v₂)` 逐位等于 `n_cells·h³`**
  （`solid_cylinder` @ 0.5 mm：1360 面、`300.000000 mm³`、误差 `0.00e+00`）。
  单位只在 `MM = 1e3` 一处换算。
- **插值器** `visualization/morph.py`：默认 **occupancy flow** —— A 沿自身测地距离从接触区退场
  （`t: 0 → 0.85`），B 沿自身测地距离从接触区生长（`t: 0.40 → 1`），两窗重叠保证每帧连通。
  48 帧实测**每帧连通块恒为 1**；SDF 线性混合备选方案中点会碎成 21 块，故不作默认。
  测地距离必须是六邻域 BFS（欧氏距离会让生长前沿跨过缝隙，炸成 112 块）。
  体积**不守恒**（`2400 → 2175` 格），manifest 与报告都写明这是插值产物。
- **六个场面板** `visualization/field_views.py`：`geometry` / `temperature_surface` /
  `temperature_cut` / `joule_heat_cut` / `potential_or_current` / `radiation_metric`，
  四个结构（`initial_barrel` + 三条折返路径）× 两种工况 = **69 个图，`OK` 57 / 占位 12**。
  切面选**材料最多**的平面；若多个平面并列（折返路径沿该轴填满），取并列段**中点**，
  否则 `argmax` 会静默返回第 0 层夹持面。
- **无稳态解不画场**：`initial_barrel` / `compare_1` / `compare_2` 在官方 100 V 下
  `OVER_TEMPERATURE`，温度/焦耳热/辐射面板一律是 `NO STEADY STATE SOLUTION` 占位图，
  绝不使用最后一轮迭代温度（那是 1e7 K，不是温度）。同理，`structures.json` 里
  非 `OK` 工况的 `power_W` / `R_Ohm` / `P_band1_W` 全部写 `null`。
- **七个独立可行性状态（不是一句话）** `visualization/constraint_status.py`：
  `solver_status` / `thermal_constraint_status` / `volume_constraint_status` /
  `connectivity_status` / `electrode_status` / `radiation_validation_status` /
  `overall_feasibility`。核心规则：**求解器收敛不等于设计可行** ——
  `candidate_meander` 在官方 100 V 收敛、`R = 3.034 Ω`、`P = 3295 W`，但三维
  `T_max = 3554 K > 3273.15 K`，超限 281 K → `INFEASIBLE`。`OVER_TEMPERATURE`
  （8000 K 中止）是"已证明无稳态解"，判 `VIOLATED` 而非 `UNVERIFIED`。
  当前 **0 / 4 个结构满足全部官方约束**（`candidate_meander` 唯一收敛，也超温）。
  辐射可信度（`BLOCKED_RADIATION_GEOMETRY` / `UNVERIFIED`）是目标量属性，
  **不参与可行性判定**。
- **体积两套口径，不得混用**：0.1 mm 设计格（官方 296 400 格 = 296.400 mm³，
  体积约束在此生效）与 0.5 mm solve 格（meander 271.88 mm³，-8.3% 栅格化差）。
  `structures.json` / HTML / 报告都双列给出，并注明每格的用途。
- **9b/9v 电阻差异审计** `p9v-audit`：把 `R_9b/R_9v = 3.774/3.034` 分解成四个
  有名字的因子（路径长度²、体积、电阻率取值、fold 因子），代数恒等式残差为 0。
  差异来自**两种模型**：9b 是 0-D 均匀丝恒等式（`rho(T_limit)`、解析体积、最优折返长度），
  9v 是 0.5 mm 体素三维场解（真实路径、真实体积、随 `T(x)` 逐格变化的电阻率）；
  0-D 集总温度与三维峰值温度**不可同精度比较**。未修改任何物理参数。
  同一命令还独立复核 morph 端点（重采样往返逐位还原 + 逐帧
  `n_cells·h³` 对照 manifest 声明体积），写 `runs/phase9v/consistency_audit.json`。
- **morph 逐帧诚实标注**：每帧 label 为 `DEMO / UNCONSTRAINED INTERPOLATION`，
  逐帧 `volume_mm3` 与官方 296.400 mm³ 的偏差写进 manifest；端点几何 hash
  与真实输入比对（`endpoint_check: PASS`），不守恒（中段体积超端点 55%）已声明。
- **真实历史分支已实现且严格校验**：`p9v-history --history <json>` 要求
  `schema = naura.history/2`（旧夹具 `phase9v.history/1` 仍可读）、
  `provenance.optimiser` 与 `run_id` 非空、step 严格递增、每步带 `solver_status`
  与几何来源（`mask_npy`）。任一不满足返回 `BLOCKED_INVALID_HISTORY` 并列出全部错误；
  通过则输出 `history_frames/*.png`、`history.mp4`、`history_metrics.csv`、
  `history_manifest.json`，**帧与帧之间不插值**。一旦本次判定为 BLOCKED，会**删除上一次
  留下的 history 视频**，避免页面把旧视频当成本次结果。配套写入接口
  `visualization/history.py::DesignHistoryRecorder` 已为 SAC / BESO 备好：每步记录
  修改前后几何（含 hash）、`reward`、`accepted/rejected`、七状态可行性、PDE 状态与
  最优可行结构（`best_feasible` 只晋升可行设计）；无真实历史时仍
  `BLOCKED_NO_REAL_HISTORY`，**不生成伪造轨迹**。
- **离线页面** `runs/phase9v/review.html`：全部相对路径，含七状态判定表、每候选逐项
  证据卡（solver/热/体积/连通/电极/辐射 + 体积偏差 + R/P/T_max）、两套体积的数值表、
  morph 视频、BLOCKED 说明、四结构六面板画册（占位图也列出并标红）、六方位转盘
  （原生 JS，无外链）。
- 报告 `reports/phase9_visualization.md`（9 节：七状态判定、9b/9v 差异分解、morph
  端点与逐帧体积复核、真实历史接口、渲染器自检、"真实 vs 演示"逐项对照）；
  单测 `tests/unit/test_phase9v.py`（53 项，含七状态红线、审计恒等式、history/2 接口、
  HTML 状态卡回归）；复现脚本 `scripts/phase9_commands.ps1 -V9`。

### 第九阶段真实搜索：第一条三维拓扑演化链路（`phase9s`）

> **本轮已真实运行一个小规模搜索**（8 次迭代 × 2 候选 = 16 个被求解器实际评价过的结构），
> **未启动 SAC、未调用 COMSOL、未预设任何目标形貌**。官方 100 V 为唯一正式目标，
> 300 W 仅作 `DIAGNOSTIC_NOT_OFFICIAL`。配置 `configs/search3d.yaml`。

- **统一评价** `official3d/design_eval.py`：`solver_status` / `electrode_status` /
  `connectivity_status` / `equal_volume_status`（设计格整数**等式**，不是上限）/
  `steady_thermal_status` / `transient_thermal_status` / `radiation_validation_status` /
  `lifetime_status` 八项独立判定 + `overall_feasibility`。未验证的辐射与寿命一律
  `UNVERIFIED`，**正式 reward 为 `None`**——不得用不可靠的 0–3 µm 功率做奖励。
- **通用三维动作** `official3d/moves3d.py`：局部 `add` / `remove` / 成对 `swap` /
  连通小组 `redistribute`；电极 pad 永不改动、每步六邻域单连通；`swap`/`redistribute`
  严格保持 solve 格 2400 格。无螺旋/折返/线宽/间距参数。
- **两级真实搜索** `official3d/search3d.py`：每个候选先跑**真实等温电场 PDE**（约 9 ms，
  标 `SCREEN_ONLY`），入选候选再用**完整 100 V 耦合求解器 + 300 W 诊断求解**复评
  （约 0.8 s）。接受条件硬性要求：动作合法 + 筛选电阻严格提高 + 真实求解未开路。
  被拒绝的候选也保留在历史中并写明原因。最优候选按筛选目标保留；
  `best_feasible` 仍为 `None`（无可行结构）。
- **真实历史与动画**：`runs/search3d/history.json`（`naura.history/2`，含修改前后几何、
  动作、accepted/rejected、目标、R/P/T_max、体积、连通、求解状态、hash、PDE 次数、
  累计成本）→ `p9s-history` → `runs/phase9v/history.mp4`/`.gif`（
  **`ACTUAL OPTIMIZATION HISTORY`**，与 `DEMO MORPH` 严格分开）。`p9v-all` 会自动发现
  这份真实历史，不会把它降级回 `BLOCKED_NO_REAL_HISTORY`。
- **实测**：16 步 = 8 接受 + 8 拒绝，41 次 PDE、累计 6.86 s；筛选电阻
  `4.066e-5 → 4.114e-5 Ω`（+1.2%，仅 SCREEN_ONLY），**0 个满足官方约束**。
  100 V 下所有入选候选仍是 `ABORTED_OVER_TEMPERATURE`；体积在 0.5 mm solve 格为
  300.0 mm³，官方 0.1 mm 设计格为 296.4 mm³，两者不可混用。
- 单测 `tests/unit/test_search3d.py`（八状态分离、等体积等式、动作不变量、
  两级搜索、真实动画标签）；复现命令见下方与 `scripts/phase9_commands.ps1 -P9S`。

### 第九阶段全局探索（`phase9s2`：全局动作 + SAC 连续动作空间）

> **本轮不再增加局部随机次数**，而是先审计搜索空间，再让动作能一次移动
> O(10²–10³) 格。仍**未启动 SAC、未调用 COMSOL、未预设螺旋/蛇形/折返目标**。
> 报告 `reports/phase9s2_global_search.md`。

- **空间审计** `official3d/search_space_audit.py`：2400 格 @0.5 mm = 300.000 mm³
  与官方 296 400 格 @0.1 mm = 296.400 mm³ 差 1.215%，且官方体积在求解格上
  是 2371.20 格非整数；D8 包络为 `ENVELOPE_UNVERIFIED`；初始件有 80 条并联
  通道（3D excess≈0、测地=直线），局部动作最多移动 4 格/步，单连通修复会
  拒绝任何切断 z 层的操作。所有动作前后 R/体积/路径由真实 PDE+BFS 重算。
- **全局动作** `official3d/global_moves3d.py`：`region_redistribute` /
  `path_extend` / `curve_reroute` / `cross_section_change` / `multiscale_update`
  / `implicit_field_update`。电极固定、整数体积守恒、单连通在**同一动作内**
  保证；每次输出 `shortcut_flag`（并联通道数上升即 `SHORTCUT_INTRODUCED`）。
  `helix_test`/`serpentine_test` 仅用于表达能力测试，**不是**搜索目标。
- **可行性优先搜索** `official3d/search3d_global.py`：先过电极/连通/等体积
  门槛，再用真实等温 PDE + **真实 300 W 诊断 PDE** 做 `SCREEN_ONLY` 代理
  （禁止再用 300 K 等温功率算 6 万 K 的伪温度），最后只对入选候选跑真实
  100 V 耦合复评。历史分别记录 current / accepted current / best SCREEN_ONLY /
  **best physical feasible（无可行则为 `None`）**。
- **SAC 连续动作接口** `official3d/action_space3d.py`：多尺度 RBF（108 维）、
  局部空间基（36 维）、隐式神经场（8 维，未训练）三种 `z -> 3D field` 空间；
  每个动作记录参数、实体化几何、hash 与约束修复格数。实测 10 个随机动作
  分别产生 **7 / 10 / 4 个不同 hash**，单动作最多改动 1353–1612 格。
- **实测短搜索**：12 步（6 接受/6 拒绝）、31 次 PDE、8.47 s，单步最多
  移动 1570 格，筛选 R `4.39e-5 → 1.41e-4 Ω`（仅 SCREEN_ONLY）；
  **0 个官方可行**，`best_feasible = None`，100 V 仍全部 `ABORTED_OVER_TEMPERATURE`。
- CLI `p9s-global` / `p9s-history --history runs/search3d_global/history.json`，
  动画标 **`ACTUAL GLOBAL SEARCH HISTORY`**，含四项 best、PDE 次数与累计成本；
  单测 `tests/unit/test_search3d_global.py`（18 项）。


## 3. 快速开始

```powershell
cd .
python -m naura_topopt doctor                      # 环境诊断
python -m naura_topopt validate                    # 数值验证（PASS/FAIL）
python -m naura_topopt optimize --dry-run          # 只打印计划，不计算
python -m naura_topopt optimize --max-evals 15     # 真实 SIMP+MMA 优化（低成本）
```

所有命令支持 `--config / --seed / --output / --device / --dry-run / --max-evals / -v`。
昂贵命令默认需显式预算；正式训练/仿真**不会**被 Codex 自动启动。

## 4. PowerShell 命令

```powershell
python -m naura_topopt doctor          # 环境/GPU/COMSOL 诊断
python -m naura_topopt validate        # 数值验证套件
python -m naura_topopt optimize        # SIMP+MMA 拓扑优化
python -m naura_topopt baseline        # 严格实体基准（第四阶段）
python -m naura_topopt mesh-study      # 第六阶段：嵌套网格族收敛与一致性审计（--grids 21 41 61 81 121 161）
python -m naura_topopt thermal-audit   # 第六阶段：传热机理审计（边界/热收支/热阻分解/k_void 极限）
python -m naura_topopt objective-study # 第六阶段：目标函数可行性与约束重构（体积/target/布局余量扫描）
python -m naura_topopt v2-bench        # 第六阶段：v2 模型 8 方法统一基准（--grid nx ny / --no-refine）
python -m naura_topopt audit           # 第五阶段：原始结构主导性物理审计（结论已作废，仅溯源）
python -m naura_topopt multistart      # 第五阶段：多起点实体搜索（--volume-mode cap/fixed）
python scripts\verify_solid_env.py     # 第五阶段：SAC 实体环境验收（无训练）
python -m naura_topopt robust-simp     # 三投影鲁棒 SIMP（第四阶段）
python -m naura_topopt beso            # 双向离散实体优化（第四阶段）
python -m naura_topopt binary-study    # 二值实体质量优化与损失分析（第三阶段）
python -m naura_topopt mma-check       # MMA 正确性核验（第三阶段）
python -m naura_topopt generate-data   # 代理模型数据生成
python -m naura_topopt train-surrogate # 代理模型训练（昂贵，手动）
python -m naura_topopt train-rl        # SAC 训练（昂贵，手动，实体奖励）
python -m naura_topopt hybrid --solid  # 实体混合优化（无 checkpoint 时 SAC 轨 BLOCKED）
python -m naura_topopt verify          # COMSOL 高保真验证（本机 BLOCKED）
python -m naura_topopt benchmark       # 公平对照（14 方法 / 4 类工况）
python -m naura_topopt render          # 结果绘图
python -m naura_topopt export          # 几何导出
python -m naura_topopt report          # 技术报告
python -m naura_topopt p9v-all         # 第九阶段可视化：morph + fields + html + 报告（~30 s）
python -m naura_topopt p9s-search --steps 8 --proposals 2 --seed 7  # 真实局部三维搜索（低成本，~7 s）
python -m naura_topopt p9s-history --fps 4  # 局部搜索动画（ACTUAL OPTIMIZATION HISTORY）
python -m naura_topopt p9s-global --probe-only --spaces rbf,local,neural  # SAC 动作空间接口测试
python -m naura_topopt p9s-global --steps 6 --proposals 2  # 全局短搜索（~17 s）
python -m naura_topopt p9s-history --history runs/search3d_global/history.json --fps 4  # 真实全局动画
python -m naura_topopt p9v-morph --frames 48   # 形状演化（DEMO，不是优化轨迹）
python -m naura_topopt p9v-fields      # 四结构 × 六类场面板（--names / --no-turntable）
python -m naura_topopt p9v-history     # 真实设计历史（当前 BLOCKED_NO_REAL_HISTORY）
python -m naura_topopt p9v-html        # 离线 review.html（相对路径）
```

查看任一命令参数：`python -m naura_topopt <command> --help`。

### 传统 SIMP 优化
```powershell
python -m naura_topopt optimize --config configs/simp_mma.yaml --max-evals 40 --seed 0
```
输出：`runs/optimize_*/history.json`、`density_final.npy`、`convergence.png`、`summary.json`。

### 二值实体优化与损失分析（第三阶段）
```powershell
python -m naura_topopt optimize --config configs\simp_mma.yaml --max-evals 20 --seed 0 --with-mechanics
python -m naura_topopt binary-study --density runs\optimize_<时间戳>\density_final.npy --local-iter 8
```
输出：`reports/binary_structure_loss.md`、`runs/binary_study_*/binary_study_report.json`、
`projection_sensitivity.png`、`threshold_sensitivity.png`、`design_maps.png`。报告对比
Original/Continuous/Binary/Repaired 的 RMSE/标准差/最大应力/体积分数/可行性与损失归因。

### MMA 正确性核验（第三阶段）
```powershell
python -m naura_topopt mma-check --seed 0
python -m pytest tests\unit\test_mma.py tests\unit\test_mma_verification.py -q
```
结论：当前 MMA 为单侧固定渐近线 CCSA 变体（非标准 MMA），一阶一致、可行、有界；
独立双侧参考实现仅作 oracle。见 `reports/mma_correctness.md`。

### COMSOL 验证（本机 BLOCKED）
```powershell
python -m naura_topopt verify --config configs/comsol.yaml
python -m naura_topopt doctor                                   # 查看 interface_status / 授权 UNVERIFIED
python comsol_models\scripts\verify_comsol_integration.py --output runs\comsol_integration
```
检测到非标准补丁目录时仅报告授权 `UNVERIFIED`，**不修改许可证、不破解、不绕过**。MPh 未安装 → 接口 `BLOCKED`，不伪造任何结果。

在用户确认合法授权且安装 MPh 后，8 步验证脚本（进程启动/关闭、建 MPH、参数读写、小规模求解、重载、Python 对照）才会推进；缺官方几何时相应步骤标记 BLOCKED。详见 `reports/comsol_integration.md`。

### RL 训练（用户手动）

先安装 torch/SB3（见 `docs/RL_SETUP.md`），再验证链路（低成本，非训练）：

```powershell
python scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
python -m pytest tests\unit\test_rl_readiness.py -q
```

验证 9 项：torch 导入、CUDA/GPU 识别、Gymnasium check_env、SAC 建模、Actor/Critic 前向、Replay Buffer、checkpoint 存读、TensorBoard/CSV 日志、中断保护。报告在 `runs/rl_readiness/rl_readiness_report.json`。

正式训练（用户手动，Codex 不启动）：

```powershell
python -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 50000 --seed 0 --device cuda
# 短训练（接口冒烟）
python -m naura_topopt train-rl --config configs\sac.yaml --timesteps 500 --device cpu
# 恢复
python -m naura_topopt train-rl --resume runs\rl_<时间戳>\checkpoints\model_2000.zip --timesteps 20000 --device cuda
```

checkpoint、TensorBoard、CSV/JSONL 日志保存在 `runs/rl_*/`。中断自动保存 `model_interrupted.zip`。状态详见 `reports/rl_readiness.md`。

### 代理模型训练（用户手动）
```powershell
python -m naura_topopt generate-data --n-samples 64
python -m naura_topopt train-surrogate --config configs/surrogate.yaml
```

### 混合优化（实体模式）
```powershell
python -m naura_topopt hybrid --config configs\benchmark_quick.yaml --solid
```
流程：SAC 候选 → 0/1 实体化与几何检查 → 快速 PDE 筛选 Top-K → 离散局部优化 → 热–结构统一重评 → 最优可行实体。无 checkpoint 时 SAC 轨 `UNTRAINED / BLOCKED`，Random Search + 局部优化作为独立基准轨；无 COMSOL 时标 `DEMO_FEM_ONLY`。

### 基准对照（统一二值评价 + 4 类工况）
```powershell
python -m naura_topopt benchmark --config configs/benchmark_quick.yaml --methods "Full Solid" "Volume-Matched Baseline" Original SIMP-MMA MultiStart-MMA SIMP+Binary RobustSIMP BESO CMA-ES "Random Search" RandomSearch+Local SAC SAC+Local SAC+MMA
python -m naura_topopt benchmark --config configs/benchmark.yaml   # 正式配置（手动，长）
```
输出 `runs/benchmark_*/benchmark_results.json` 与 `benchmark_summary.json`：统一二值 RMSE、应力/位移、几何与热结构可行率、分阶段 PDE 成本、训练成本摊销、四类工况（训练负载 / 未见负载 / 未见热源位置 / 未见换热）与最差工况。**无 checkpoint 时 SAC / SAC+Local / SAC+MMA 标 `UNTRAINED` 并 SKIP；Random Search 是独立基线。**

### 绘图与导出
```powershell
python -m naura_topopt render       # 12 类第四阶段图，缺数据标 DATA UNAVAILABLE
python -m naura_topopt export --density runs\optimize_<时间戳>\density_final.npy
python -m naura_topopt report
```
STL 为二维拉伸 DEMO；STEP 无 CAD 内核 → `BLOCKED_CAD_EXPORT`。

## 5. 常见错误处理

| 现象 | 原因 | 修复 |
|---|---|---|
| `ModuleNotFoundError: numpy` | 依赖未装 | `python -m pip install -e .` |
| `torch not installed` | 未装 RL 依赖 | `python -m pip install -e ".[rl]"` |
| `Config file not found` | --config 路径错 | 用 `configs/` 下已有文件 |
| `Heat solve did not converge` | 奇异边界/惩罚过大 | 检查 Dirichlet BC，降低 p |
| COMSOL `BLOCKED` | 未安装 MPh / 授权 UNVERIFIED | 用户确认合法授权 + `pip install MPh JPype1`，或继续用 Python-only DEMO |
| `STEP BLOCKED` | 无 CAD 内核 | 保留 STL（不改名），安装 CAD 内核后再导出 |
| `cublas / CUDA driver insufficient` | wheel 与驱动/CUDA 不匹配 | RTX 5070 Ti 用 `cu128` wheel 且驱动 ≥555；见 `docs/RL_SETUP.md` |
| `final_feasible=UNKNOWN` | 未接力学或 COMSOL | 属正确行为，不可强行判 PASS；接入热–结构 FEM 后重评 |

## 5.1 阶段报告（基于实际检查/运行）

| 报告 | 内容 | 状态 |
|---|---|---|
| `reports/code_audit.md` | 逐行源码审计、问题与修复记录 | DONE |
| `reports/objective_consistency.md` | 11 K vs 43 K 根因与修复、回归验证 | DONE |
| `reports/physics_validation.md` | 热学/拓扑/力学验证实测 | DONE（高保真 BLOCKED） |
| `reports/rl_readiness.md` | SAC 链路准备检查（第三阶段增强） | ENV PENDING（torch 未装） |
| `reports/comsol_integration.md` | COMSOL 授权/接口状态与 8 步验证 | BLOCKED（授权 UNVERIFIED） |
| `reports/binary_structure_loss.md` | 二值实体损失、敏感性曲线、四设计对比 | DONE（第三阶段） |
| `reports/mma_correctness.md` | MMA 身份判定、梯度检查、独立基准 | DONE（第三阶段） |
| `reports/phase4_baseline.md` | Full Solid / Volume-Matched / Original 严格实体基准 | DONE（第四阶段） |
| `reports/robust_simp_analysis.md` | 三投影阈值/体积顺序、梯度、二值实体结果 | DONE（第四阶段） |
| `reports/beso_validation.md` | 热伴随灵敏度双向离散搜索与体积守恒验证 | DONE（第四阶段） |
| `reports/binary_rl_design.md` | 实体 RL 环境 + 混合系统分阶段收益 | DONE（第四阶段，SAC UNTRAINED） |
| `reports/benchmark_fairness.md` | 14 方法 × 4 工况公平对照与成本归因 | DONE（第四阶段，DEMO） |
| `reports/phase4_delivery.md` | 第四阶段交付总表、测试、阻塞项 | DONE |
| `reports/baseline_dominance_audit.md` | Original 主导根因、八项一致性核验 | DONE（第五阶段） |
| `reports/objective_physics_analysis.md` | 目标数学定义、bias vs std、非单调性、体分约束性质 | DONE（第五阶段） |
| `reports/multistart_binary_optimization.md` | 多起点实验与收益归因（初始化/算法/预算）| DONE（第五阶段） |
| `reports/phase5_comparison.md` | A/B 两类公平对照、成本、泛化 | DONE（第五阶段） |
| `reports/phase5_delivery.md` | 三个终问回答、交付清单、阻塞项 | DONE（结论已被第六阶段作废） |
| `reports/phase6_mesh_convergence.md` | 嵌套网格族、A0–A3 消融、收敛阶、热流守恒误差 | DONE（第六阶段） |
| `reports/phase6_thermal_mechanism.md` | 对流 bug、边界归属、热收支、热阻分解、k_void 极限 | DONE（第六阶段） |
| `reports/phase6_objective_feasibility.md` | 三目标动态范围、target 旋钮性、约束语义、布局余量 | DONE（第六阶段） |
| `reports/phase6_v2_benchmark.md` | 8 方法基准、2× 细化、收益归因、SIMP→二值 gap | DONE（第六阶段） |
| `reports/phase6_delivery.md` | 四个终问回答、遗留问题 L1–L7、阶段七准入判据 C1–C5 | DONE（第六阶段） |
| `reports/phase7_physical_definition.md` | v2 冻结与 8 项诊断、v3 场景定义、15 项物理审计、目标与约束 | DONE（第七阶段） |
| `reports/phase7_mesh_convergence.md` | 4 级嵌套网格、Richardson 收敛、双误差棒、排序稳定性、面积偏差披露 | DONE（第七阶段） |
| `reports/phase7_baseline_comparison.md` | 19 方法统一基准、PDE 成本、体分匹配、固定体分类实验 | DONE（第七阶段） |
| `reports/phase7_layout_opportunity.md` | 五级收益分解、连通块消融、体分归因、增益/误差比 | DONE（第七阶段） |
| `reports/phase7_rl_admission.md` | C1–C5 逐条判定、动作空间/奖励/一致性、翻转条件 | DONE（第七阶段，历史） |
| `reports/phase8_physical_cases.md` | v4 物理定义、18 项审计、能量收支、网格与成对误差 | DONE（第八阶段） |
| `reports/phase8_topology_variation.md` | 15 工况最优拓扑、IoU 矩阵、通路统计 | DONE（第八阶段） |
| `reports/phase8_cross_case_performance.md` | 交叉性能矩阵、最大遗憾与可分辨性、通用布局代价 | DONE（第八阶段） |
| `reports/phase8_robust_optimization.md` | 五种聚合的固定实体、专用 vs 通用 | DONE（第八阶段） |
| `reports/phase8_rl_admission.md` | 尺度无关 C1–C5、八项价值检查 → `RL UNNECESSARY` | DONE（第八阶段） |
| `reports/phase8_delivery.md` | 工件清单、五问五答、复现命令、明确没做的事 | DONE（第八阶段） |
| `reports/phase7_delivery.md` | 五个终问回答、四个修复缺陷、状态清单、下一步 | DONE（第七阶段） |
| `reports/phase9_official_model.md` | 官方量逐条原文、派生量、8 项 UNVERIFIED、设计格 vs 求解网格 | DONE（第九阶段） |
| `reports/phase9_electric_thermal.md` | 三个电阻参照、100 V 判定、电阻余量、两波段辐射、稳态/瞬态温度 | DONE（第九阶段） |
| `reports/phase9_verification.md` | 44 项数值验收逐条（PASS/INFO/FAIL）、网格收敛明细、未做项 | DONE（第九阶段，gate PASS） |
| `reports/phase9_evaporation_audit.md` | B 符号冲突、两变体数值差、寿命区间、起伏单胞 | DONE（第九阶段，寿命不宣布） |
| `reports/phase9_design_space.md` | 统一评价、电阻网格收敛、关键回答、RL 准入表 | DONE（第九阶段，RL UNTRAINED） |
| `reports/phase9_delivery.md` | 交付清单、CAD 状态、复现命令、明确没做的事、与 v4 关系、**六个必答问题的数据依据** | DONE（第九阶段） |
| `reports/phase9_feasibility_review.md` | P1 修订：`R=ρL²/V` 窗口、临界长度、实测折叠/逃逸因子、**可行窄带**与两条包络 | DONE（第九阶段补充） |
| `reports/phase9_radiation_objective_audit.md` | A1+A3+C：严格功率分解、300 W 诊断定位、两种面积估计器、自遮挡收敛、`BLOCKED_RADIATION_GEOMETRY` | DONE（第九阶段补充） |
| `reports/phase9_volume_consistency.md` | B：解析/设计格/求解格/STL 四层体积台账、水密性、朝向修复 | DONE（第九阶段补充） |
| `reports/phase9_rl_admission_recheck.md` | P4+P5：排序随网格变化、允许的奖励形式、准入结论 | DONE（第九阶段补充，RL 仍 UNTRAINED） |
| `reports/phase9_visualization.md` | 9v：画了什么、什么是真实求解、什么是演示插值、占位图、渲染器自检、7 条已知限制 | DONE（第九阶段可视化） |

## 5.2 阶段命令脚本

```powershell
cd .
.\scripts\phase3_commands.ps1     # 第三阶段低成本链
.\scripts\phase4_commands.ps1     # 第四阶段：基准/鲁棒SIMP/BESO/实体RL/混合/公平基准/报告
.\scripts\phase5_commands.ps1     # 第五阶段：审计/多起点(cap+fixed)/SAC验收/公平对照/测试
.\scripts\phase6_commands.ps1     # 第六阶段：网格研究/机理审计/目标研究/v2基准/8张图/回归
.\scripts\phase7_commands.ps1     # 第七阶段：v2冻结/v3审计/4级网格/19方法基准/收益分解/多工况/RL准入/12张图
.\scripts\phase8_commands.ps1 -All  # 第八阶段：v3冻结/v4审计/15工况/单工况优化/交叉矩阵/鲁棒/网格/准入/11图6报告
.\scripts\phase9_commands.ps1 -All  # 第九阶段：P0冻结/P1几何/P2电学/P3辐射+热/P4蒸发/P5验收/P6评价/P7导出+13图6报告
.\scripts\phase9_commands.ps1 -B9   # 第九阶段补充：单位审计/体积台账/功率分解/辐射审计/可行性/双目标/网格/4份报告
.\scripts\phase9_commands.ps1 -V9   # 第九阶段可视化：morph/gif/mp4 + 四结构场图 + 离线页面 + 可视化报告
.\scripts\phase9_commands.ps1 -P9S  # 局部真实 3-D 搜索 + 真实历史动画（约 10 s）
.\scripts\phase9_commands.ps1 -P9S2 # 搜索空间审计 + 全局动作 + 连续动作探针 + 短搜索（约 40 s）
.\scripts\phase9_commands.ps1 -P9S3 # 0.1 mm 设计格 + 非物理接触守卫 + 三级筛选（约 3 min）
.\scripts\phase9_commands.ps1 -ORL  # 官方 RL 统一系统：冻结配置/接口验证/dry-run/离线经验/评价/交付报告（约 30 s）
```
脚本只跑低成本测试；正式训练段以 `[USER ONLY]` 注释标出，需装好 torch 后用户手动解除。

### Phase 9s3 — 0.1 mm 设计格与三级电学筛选

`official3d/multires3d.py` 把四种分辨率分开记账：0.1 mm 设计格（生成与几何验证）、
0.5 mm 粗物理格（快速筛选）、0.2 mm 间隙可解析验证格、0.1 mm 高精度目标格
（直接 LU 全坯求解 >300 s，标 `BLOCKED_COST`）。粗化时逐界面对比设计体素的真实
面对面接触数，`phantom_edges > 0` 或连通块/电极变化即禁止用粗格电阻排序。
解析圆柱体积、0.1 mm 光栅体积、0.5 mm 光栅体积分别记录，不混用等体积口径。

`official3d/search3d_s3.py` 实现 L1 几何/拓扑 → L2 真实等温 PDE（粗格 + 间隙可解析
中格）→ L3 真实 100 V 电热耦合复评；每级独立记录耗时与 PDE 次数。
`reservoir_constriction` 以随机游走窄通道 + 端部储料保持 0.1 mm 格数守恒，
能生成迂曲度 >1、截面远小于原坯的连续路径；`series_path_benchmark` 是独立标注的
诊断基准（不是 RL 结果、不是官方可行结构）。连续动作仍为 RBF / 局部基 / 隐式场，
不启动 SAC 训练。`SCREEN_ONLY` 电阻永不升格，`best_feasible` 在无 100 V 全门槛通过时保持 `None`。

```
python -m naura_topopt p9s3-check                        # 体积台账 + 守卫 + 串联诊断
python -m naura_topopt p9s3-audit --probe-n 3            # 六种全局动作 + 三种连续动作审计
python -m naura_topopt p9s3-search --steps 4 --proposals 2
python -m naura_topopt p9s-history --history runs/search3d_s3/history.json --fps 4
python -m naura_topopt p9s3-all                          # 以上合并 + reports/phase9s3_design_lattice.md
python -m naura_topopt orl-all                           # 官方 RL 统一系统全链路 + reports/official_rl_delivery.md
```

### 5.7 真实三维 SAC 训练（已授权执行）

> 用户任务书（2026-11-23）明确授权 agent 自行启动训练、采集数据、跑物理仿真与重复实验；
> 旧的「正式训练必须由用户手动启动」限制**在本轮撤销**（见 `AGENTS.md` 规则 103）。
> 授权**不放宽任何物理口径**：100 V、3000 °C、材料物性、等体积约束一律不动。

- **真实训练循环** `official_rl/train_runner.py`：真正的 off-policy SAC——双 critic + target polyak、
  重参数化 actor、自动熵温、Replay Buffer、按步 telemetry、周期 checkpoint、断点续训、
  非有限损失/发散/动作退化/奖励停滞/PDE 失败率自动停机。设备 `cuda`（RTX 5070 Ti）。
- **稠密学习信号** `official_rl/training_signal.py`：只用真实测量——L0 几何、L1 `SCREEN_ONLY`
  等温电阻（粗化守卫 `RANKABLE` 才可用）、300 W 诊断热场；势函数塑形（Ng et al. 1999）
  朝 phase9b 必要条件点 `R≈3.774 Ω`，越界有惩罚，因此**电阻无界增大无法刷分**。
  辐射/寿命未验证 → 正式 reward 恒为 `None`。
- **真实 100 V 复评**：每 `official_eval_period` 步与末步对当前接受设计执行真正的
  电-热-辐射耦合求解；`official_feasible_structures` 由真实结果统计，
  `OVER_TEMPERATURE` 时 `T_max_K=None`（不编造温度）。
- **公平对照驱动** `scripts/run_rl_experiments.py` + `configs/train_experiments.yaml`：
  同一 12 维分层动作空间、同一 L1 物理、同一课程比例、同一预算，比较
  `random` / `global_search` / `sac_standard` / `sac_full`，并做多种子复验。
  课程用 `curriculum_mode="fractional"`，使不同预算的运行课程暴露可比。
- **交付构建** `scripts/build_rl_deliverables.py`：真实历史动画（`naura.history/2`，按 stride
  抽样、**零插值**）、最佳结构 STL（签名体积 + 水密/非流形边审计）、学习曲线、
  官方 100 V 与 300 W 诊断场图、离线 `review.html`、`reports/official_rl_training.md`。

```
# 需要 torch 环境（本机 E:\Apps\Python312，torch 2.11.0+cu128 / CUDA 12.8）
E:\Apps\Python312\python.exe scripts\run_rl_experiments.py --config configs\train_experiments.yaml --skip-existing
E:\Apps\Python312\python.exe scripts\build_rl_deliverables.py --run sac_full_s0_6000
```

**已完成的真实运行**（`sac_full_s0_6000`，cuda）：6000 步 / 5953 次梯度更新（权重改变核验 `True`）/
23 个 checkpoint / 最佳 `SCREEN_ONLY` 电阻 `0.007577 Ω`（初始 `4.06e-5` 的约 187 倍）/ 合法动作率
`0.8635` / 去重几何候选 `5181` / 真实 100 V 耦合复评 `61` 次（全部 `OVER_TEMPERATURE`，官方可行 `0`）/
墙钟 `4093 s` / 历史动画 88 帧（stride 20，零插值）。正式 reward 与官方评分仍为 `None`。

> 结果目录：`runs/official_rl_train/<run_id>/`（`telemetry.jsonl`、`checkpoints/`、
> `history.json`、`history_masks/`、`result.json`）；对照表
> `runs/official_rl_train/experiments/comparison.json`；交付 `runs/official_rl_train/delivery/`。

### 5.8 训练过程实时监控（已集成进真实训练循环）

`official_rl/monitoring.py` 不是独立演示程序：所有数字由 `TrainingRunner.run()` 从真实
环境步、真实 SAC 更新、真实 PDE 与真实独立评估直接传入；缺失指标在终端显示 `N/A`，
绝不插值、不伪造。配置在 `configs/train_experiments.yaml` / `configs/train_long.yaml`
的 `compute` 段（`monitor_*` / `tensorboard` / `eval_*`）。

- **终端**：Rich 实时表格，显示 Episode、环境步、Reward 及滑动均值、独立评估 Reward、
  Success Rate、物理可行率、Actor/Critic Loss、Q、logp/Alpha、合法动作率、
  历史最优 `SCREEN_ONLY` 电阻（官方可行值不存在则显示 `N/A`）、步速、GPU 显存、已用时间与 ETA。
- **TensorBoard 六组**：`rollout` / `eval` / `train` / `exploration` / `physics` / `system`。
  横轴在 `monitor_config.json` 与事件文件的 `_x_axis` 文本中写明：`rollout`/`eval`/
  `physics`/`system` 用环境步；`train` 与大部分 `exploration` 用梯度更新次数。
- **工程原始量**：`telemetry.jsonl` 逐步保存 12 维动作、奖励分项、硬约束状态、求解器状态、
  等体积/连通性目标值；正式 reward 始终为 `null`。
- **独立评估**：默认每 5000 环境步，固定 16 步、`B_electric_topology` 信号、固定种子、
  确定性动作；独立环境 + 全新信号对象 + 关闭归一化统计更新，不写经验池、不做梯度更新。
  `success_rate` / `physics_feasible_rate` 的定义写在 `evaluations.jsonl`，**不是官方 100 V 可行性**。
- **最优解**：`best_solutions.jsonl` 保存接受候选的设计格掩码 `.npy`、12 维动作与目标值，
  并明确标注 `official_feasible=false`（当前 100 V 无稳态）。
- **性能与恢复**：聚合统计每 `monitor_log_every` 步才落盘一次；GPU 显存只在刷新/落盘时采样。
  断点恢复读取已有 CSV/JSONL 与 checkpoint 中的 `monitor` 状态，跳过已写步数与评估。

短程验收（2–8 步，CPU，约 30 秒；**不会启动正式长程训练**）：

```powershell
Set-Location "."
& "E:\Apps\Python312\python.exe" -m pytest tests/unit/test_training_monitor.py -q
```

启动训练与查看曲线（**正式长程训练由用户手动执行**）：

```powershell
Set-Location "."

# 全新长跑（默认开启终端表格 + TensorBoard；按配置每 5000 步独立评估）
& "E:\Apps\Python312\python.exe" scripts\run_rl_experiments.py `
  --config configs\train_long.yaml --only sac_full_s0_20000

# 只查看监控数据（另开一个 PowerShell 窗口，不改训练）
& "E:\Apps\Python312\python.exe" -m tensorboard.main `
  --logdir runs\official_rl_train\sac_full_s0_20000\tensorboard `
  --port 6006
# 浏览器打开 http://localhost:6006

# 监控产物（无需 TensorBoard 也可读）
# runs\official_rl_train\sac_full_s0_20000\monitor_metrics.csv
# runs\official_rl_train\sac_full_s0_20000\monitor_aggregates.jsonl
# runs\official_rl_train\sac_full_s0_20000\evaluations.jsonl
# runs\official_rl_train\sac_full_s0_20000\best_solutions.jsonl
# runs\official_rl_train\sac_full_s0_20000\monitor_config.json
```

> 依赖：本机 TensorBoard 已从 1.10 升级到 2.21（torch 2.11 的 `SummaryWriter` 要求 ≥1.15）；
> `rich 15.0.0` 已安装。若显式关闭 `tensorboard: false`，训练仍照常运行，只是不写事件文件。

### 5.9 基于物理推导修正的 SAC（Model A/B/C 公平对照）

本轮对现有 SAC 做实质算法修正（不新增重复架构），并自主开展多随机种子对照：

- **Model A**：原始 20,002 步 SAC 历史基线（与 2000 步 3 种子 `sac_full` 一起作为基线，不重跑、不覆盖）。
- **Model B** `sac_pbrs_v2`：校准有界 PBRS + 可信 100 V 瞬态热风险；不含约束 Critic、不含物理多任务。
- **Model C** `sac_physics_v2`：PBRS + 独立约束 Critic（λ 可增可减）+ 真实物理多任务监督。
- **随机基线**：`random` 3 种子（s0 历史 + s1/s2 本轮补跑），使"是否超过随机"成为分布对分布的判断。

> **分代说明（重要）**：v1（`sac_pbrs` / `sac_physics`）**已作废**，结果保留不覆盖但**不进入判定**。
> 实测发现两处真实缺陷：①密集学习信号的阶段权重只对 `sac_full` 推进，v1 全程 2000 步停在
> `A_geometry_capability` 权重（`screen_R=0`、`thermal=0`），基础奖励里没有电学项与热学项，
> A/B/C 对照并非同课程；②`diagnostic_temperature` 辅助头回归原始开尔文，偏移/信号比 ≈ 2.6e4，
> 梯度 99.99% 浪费在"预测平均温度"。修复后按任务 §10 分代重跑为 v2（新目录，
> 旧结果保留）。详见 `AGENTS.md` 规则 108–110 与 `reports/corrected_sac_delivery.md` 第 0b 节。

公式—代码一致性报告由 `scripts/build_formula_report.py` 直接调用真实 PDE 守恒审计生成 →
`reports/formula_code_consistency.md`；PBRS 边界由 `scripts/calibrate_pbrs.py` 从真实遥测 5/95 分位
冻结为 `configs/pbrs_calibration.json`（版本哈希，gamma=0.99）。三个模型的算法开关必须由 YAML
逐运行显式给出（`corrected_config_for_run()` 钻取），方法名不再隐式启用算法。

完整复现命令见 `scripts/corrected_sac_commands.ps1`（0 校准 → 1 单测 → 2 公式报告 → 3 随机基线补种子
→ 4 v2 六次训练 → 5 多种子分析 → 6 学习曲线 → 7 多任务消融 → 8 STL/动画 → 9 汇总报告）。核心步骤：

```powershell
$PY = 'E:\Apps\Python312\python.exe'
Set-Location '.'
& $PY scripts\run_rl_experiments.py --config configs\train_random_baseline_seeds.yaml --skip-existing
& $PY scripts\run_rl_experiments.py --config configs\train_corrected_experiments_v2.yaml --skip-existing
& $PY scripts\analyze_corrected_experiments.py --budget 2000
& $PY scripts\render_corrected_curves.py `
  --experiments-dir "runs\official_rl_train\experiments,runs\official_rl_train\corrected_experiments,runs\official_rl_train\corrected_experiments_v2"
& $PY scripts\build_corrected_report.py
```

输出：`reports/corrected_sac_delivery.md`（五个必答问题的判定与证据）、
`reports/corrected_sac_analysis.json`、`runs/official_rl_train/corrected_delivery/curves/`。

**最终数据驱动判定（v2，3 种子/方法，2000 步等预算）**：Q1 学习信号增加有效经验信息——
实验支持（Model B 合法动作率 0.7057 > Model A 0.6985，去重几何 1411.3 > 1397）；
Q2 优于随机——不支持（B/C 均值减种子标准差均未超过随机的 0.004849 Ω）；
Q3 降低 100 V 真实风险——不支持（确认超温率 100%，官方可行 0，λ_thermal 饱和是退化标签而非改善）；
Q4 官方可行结构——无（全部真实复评 `OVER_TEMPERATURE`）；
Q5 只有 PBRS/约束的有效信息增益被支持，性能与物理可行性均未获支持。
`best_screen_R` 是 SCREEN_ONLY 等温量，不是官方评分。

官方 100 V / 3273.15 K / 钨物性 / 等体积约束一律未改；辐射/寿命未验证时正式 reward 仍为 `None`。

### 5.10 v2 负结果归因、三维物理可行性与 v3 针对性改进

本轮不再加训练步数、不再堆新算法模块，而是把 v2 负结果拆开：独立物理基准、模块消融、连续温度信号审计、针对性 PBRS 修复。**统一报告：`reports/unified_v3_report.md`**。

**独立三维物理基准（无 RL）**：三类结构 S0 初始圆柱 / S1 串联路径 / S2 barrel 均为 296400 整数格、单连通、每端一个接触斑块；直线导体 R∝L/A 数值标度通过。S1 在 0.2 mm 保持拓扑（0 phantom edges），0.5 mm 失效。真实修复了两个几何 bug：中心线半宽 snap 导致上端电极为空；`ogrid` 轴序写反使端点斑块落到 `(cy,cx)`。在显式标注的 **D8 外扩包络 + 端点接触假设**下，S1 的 0.2 mm 模型完成真实 100 V 稀疏辐射耦合稳态：R=35.203 Ω、P=284.063 W、T_max=1658.53 K < 3273.15 K、辐射能量残差 5.79e-6；固定源快照瞬态 T_max=1653.38 K、t_cap=null，但不是每步重解电场的全耦合瞬态。因此外扩域为 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`，**官方域仍 `UNVERIFIED`**，不得升级为官方可行性。

**v2 归因 + v3 模块隔离**：只读遥测显示 B 的 PBRS R 项在 87–95% 步数为 0，C 的 λ_thermal 饱和到 50 且热成本恒为 1，辅助头虽有真实掩码标签但 encoder/actor 输入 detached。v3 用同动作空间、同 L1 screen PDE、同课程、同 2000 步、同 seed{0,1,2} 新目录训练 C1/C2/B2（不覆盖 v2）。**台账口径**：`ablation_v3/` 目录中只有 C1/C2/B2 共 9 次新训练；A/B/C3 是既有 v1/v2 的 3-seed 结果复用，v3 未重跑，v3 分析共使用 21 份真实结果（逐文件核对见 `reports/v3_experiment_ledger.{json,md}`）。结果（mean，SCREEN_ONLY）：

| 组 | 最佳 R (Ω) | 合法动作率 | 去重几何 | Phi_R=0 | λ_thermal |
|---|---:|---:|---:|---:|---:|
| A | 0.005525 | 0.6985 | 1397 | — | — |
| B | 0.005779 | 0.7057 | 1411 | 0.910 | — |
| C1（仅约束 Critic） | 0.004357 | 0.6155 | 1231 | 0.866 | 50 |
| C2（仅辅助头） | 0.005779 | 0.7057 | 1411 | 0.906 | — |
| C3（完整 Model C） | 0.004357 | 0.6155 | 1231 | 0.866 | 50 |
| B2（物理锚定 ramp PBRS） | 0.006411 | 0.7908 | 1582 | 0.001 | — |
| Random | 0.004849 | 0.5968 | 1194 | — | — |

C1 与 C3 三个种子的三项指标逐位相同，直接证明辅助头对策略轨迹无可测影响；**C 的退化由约束 Critic 单独复现**。B2 恢复了电学势信号（Phi_R=0 从 90.97% 降到 0.08%）并显著增加合法动作率/几何多样性，但 `mean − seed_std > random mean` 的保守判据下仍未超过随机。所有方法的官方可行结构仍为 0、100 V 状态仍全为确认超温。

**七问结论**：①官方域未找到可行结构，外扩假设下有条件通过；②瓶颈在官方域表达/拓扑动作与端点接触假设，不是单纯 RL 步数；③B 的有效信息增益可重复，性能优势不可重复；④C 的退化来自约束 Critic，辅助头零效应；⑤连续 100 V 温度信号仅可作排序反馈，不能作官方评分/安全证明；⑥修正后 RL 同预算下仍不支持优于随机；⑦下一步优先做拓扑动作与官方包络/接触假设对齐。

复现命令：

```powershell
$PY = 'E:\Apps\Python312\python.exe'
Set-Location '.'
& $PY scripts\physics_feasibility_benchmark.py
& $PY scripts\coupled_series_case.py
& $PY scripts\audit_v2_attribution.py
& $PY scripts\audit_continuous_thermal_signal.py
& $PY scripts\run_rl_experiments.py --config configs\train_ablation_v3.yaml --skip-existing
& $PY scripts\analyze_v3_ablation.py
& $PY scripts\build_unified_report.py
```

全量回归测试：**382 passed / 1 skipped**（383 收集）。输出：`reports/v3_ablation_analysis.{json,md}`、`reports/unified_v3_report.md`、`runs/official_rl_train/ablation_v3/curves/`。

### 5.11 v4 物理可行候选驱动（S1 复核 → 可信辐射目标 → 可行起点 RL）

本轮**不新增任何 RL 算法模块**：B2 的 SAC 一行未改，改的是**起点**、**求解分辨率**与**排序依据**。核心问题：*已有一个数值温度合格的串联结构，RL 能否在真实物理约束下进一步改善它的有效辐射性能，并发现更优的不同拓扑？* **统一报告：`reports/unified_v4_report.md`**。

**① S1 复核 11 项全部完成，发现两处必须披露的修正**（`reports/s1_physics_review.{json,md}`）：

- **v3 的外层耦合没有收敛**：v3 用 5 次外层/1.0 K 判据，实际用尽 5 次、最后一次 dT=20.61 K。放宽到 12 次/0.2 K 后 9 次收敛，`T_max` 由 1658.53 K 变为 **1654.71 K**（Δ=3.82 K），`R` 由 35.203 Ω 变为 **35.578 Ω**。v4 全部采用收敛值。
- **整数体积投影本身改变了几何**：为凑满 296400 格补了 48648 格，其中 **46208 格落在折返间隙**，使冷态筛选电阻 8.724 Ω → 5.151 Ω（−41%）。这是投影副作用，不是物理改善；`coarse_guard` 只查粗格 phantom edge，查不出设计格层面的加粗。
- 其余复核：几何 hash/296400 格一致；0.2 mm 粗化 phantom_edges=0、拓扑保持；电学 ΣQ 与 I·U 偏差 1.52e-10；`T_max(实体)=T_max(全场)=1654.71 K` 且热点不在电极斑块；每端接触 5/5 设计格；74556 格（25.2%）在 D8 圆柱外；`solve_transient` 用的是 100 V 收敛场的**固定焦耳源快照**（源码确认不每步重解电学）；电极导热按绝热，上界 6267–10455 W（≈22× 辐射功率）`NOT_MODELED`。
- 结论仍为 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`，`official_feasible = false`。

**② 0–3 μm 净出射辐射独立验证通过（有条件）**（`reports/band1_radiation_validation.{json,md}`）：光谱积分误差 7.77e-16；稠密互易 1.39e-16、稀疏 `far_field=4` 2.60e-8；凸体自视 0.0109、逃逸 0.9968；屏蔽板视角因子 0 vs 0.1199 正对照；S1 均匀温场独立重算遮挡 17.21% vs 报告 17.35%（差 0.15 pp）。判定 `usable_as_formal_objective = true`，但**只允许同模型相对排序（差异 >2%）**，硬条件为 `h ≤ 0.2 mm`、`far_field=4` 须标注近似、必须披露电极导热缺失。硬失败项 C4b（S1 在 0.5 mm 粗化下只剩 472 胞）是**用法失败**，禁止拿它当网格误差。

**③ S1 附近的真实物理响应面（9 个候选，非拟合）**（`reports/s1_response_surface.{json,md}`）：全部为精确 296400 格，6 个蛇形族 + 2 个局部加厚 + 1 个分支，**操作未被限制为蛇形**。真实 100 V 耦合结果：`s1_base` R=35.578 Ω / T_max=1654.71 K / band1=**204.23 W**；`branch_stubs` R=33.785 Ω / T_max=1735.95 K / band1=**221.49 W（+8.45%）**——这是"存在更优不同拓扑"的**真实证据**，但由结构化物理扰动发现，不是 RL 发现的。`wire_0p3_pitch_0p6` R=9.60 Ω 已 T_max=3977.5 K 超温；`pitch_0p6/pitch_0p8/wire_0p3_p0p8` 出现 R<1 Ω 且辐射>电输入，判定为投影诱发的**并联短路**并显式剔除；`wire_0p6_pitch_0p8/local_thick_mid/local_thick_top` 几何不连通，不参与排名。

**④ 真实可行结构经验库**（`data/feasible_library/`，`src/naura_topopt/official3d/feasible_library.py`）：内容寻址 `geometry_hash`（sha256 前 20 位）、逐通道 trust map、append-on-write `index.json`。`scripts/merge_library_evidence.py` 把同一 `geometry_hash` 的记录按最强证据统一（`s1_series_box` 与 `s1_base` 同为 `6da96cdebb6f3aa4910f`，已继承真实 100 V 稳态，不新增求解，动作留痕在 `reports/library_evidence_merge.json`）。

**⑤ RL 目标改造（约束优先，不再以冷态电阻排名）**：`objective_mode=constraint_first`、`band1_objective_verified=true`，`best_feasible` 只在**真实 100 V 且 `feasible=True`** 的复评里按已验证 band1 净功率排序（`ranking_basis=VERIFIED_BAND1_NET_POWER`），`formal_objective` 仍为 `None`。新增 `init_strategy ∈ {cylinder, feasible, mixed, local}`，可行起点会带**真实端点斑块电极**而非默认整端面圆盘（否则 T/R 与库不一致：1561 K/34.6 Ω vs 1655 K/35.59 Ω，已修复）。求解分辨率提升到 **0.2 mm**（`official_eval_coarsen=2`），因为 0.5 mm 的 k=5 粗化会摧毁 2 格细导线并报出**假 OPEN_CIRCUIT**；该提升在结果里显式披露，v1–v3 与本轮不可逐位比较。

**⑥ 5 臂 × 3 seeds × 600 步正式对照**：`b2_cylinder`（无先验）、`b2_feasible`（S1 起点）、`b2_mixed`（seed0 圆柱/seed1 S1/seed2 分支）、`random`、`local`（传统局部优化基线），同一动作空间、同一 L1 筛选、同一 100 V 复评周期。判定用保守判据 `arm_mean − arm_std > random_mean`，并**同时披露先验成本**：S1 来自 v3 物理工作与响应面（9 候选、3 个真实 100 V 求解、102.6 s），可行起点在 step 0 即已可行，其"首个可行成本"不能与从圆柱出发的搜索成本直接比较。完整表格见 `reports/v4_fair_comparison.md`。

**实测结果（负结果，必须如实读）**：15 次运行各完成 600 步，每次 7 次真实 100 V 复评（step 0,100,…,600）。圆柱、随机、局部三臂 **3/3 运行全程没有一次温度合格**；带 S1 先验的两臂也只在 step 0 可行（随后 6 次复评全部超温）。全体 15 次运行在 step>0 之后的可行解 **0 个**，带先验臂 best band1 与各自起点的差值 **0.00 W**。因此本轮 RL **没有改善有效辐射、也没有发现新的可行拓扑**；`branch_stubs` 的 +8.45% 来自结构化物理扰动，不能记在 RL 账上。随机臂没有可行解，所以 `arm_mean − arm_std > random_mean` 的 band1 判据无定义，`ARM_FEASIBLE_RANDOM_NONE` 只是存在性差异，不是性能优势。

**⑦ 每次训练/优化结束自动出 `final_shape.png`**（AGENTS 规则 115，已硬编码进 `train_runner._render_final_shape`）：真实 `mask.npy`、Phase 9v 渲染器（`visualization/field_views.py::render_geometry`）、35.264°/−45° 等轴测、标注 A `+50 V` / B `−50 V`、浅色背景、标注来源与可行性状态，路径写入 `result["final_shape"]`。示例：`runs/official_rl_train/probe_v4_feasible/final_shape.png`。

复现：

```powershell
Set-Location '.'
& $PY scripts\seed_feasible_library.py
& $PY scripts\verify_s1_physics.py
& $PY scripts\validate_band1_radiation.py
& $PY scripts\build_s1_response_surface.py
& $PY scripts\merge_library_evidence.py
& $PY scripts\run_rl_experiments.py --config configs\train_v4.yaml --skip-existing
& $PY scripts\analyze_v4_experiments.py
& $PY scripts\build_v4_report.py
```

v4 全量回归测试：**389 passed / 1 skipped**（390 收集，含新增 `tests/unit/test_v4_feasible_library.py` 7 项）。输出：`reports/unified_v4_report.md`、`reports/v4_fair_comparison.{json,md}` 及 15 个运行目录中的 `final_shape.png`。

### 5.12 v5 可行结构保持的三维 RL（拓扑保护动作）

v4 的结论是 RL 在 600 步内没有产生任何新的可行结构。v5 **不增加 RL 算法**，而是替换动作机制：把膨胀式体积修复换成**等体积一对一交换 + 间隙保护 + 非法即拒绝**。**统一报告：`reports/unified_v5_report.md`**。

**① 体积投影诊断（`reports/v5_projection_diagnosis.{json,md}`）**：实测 g0（投影前蛇形 247752 格）→ g1（S1，296400 格），新增 48648 格中 46208 格在 x/y 折返间隙；**没有单胞级桥接（>8 跳桥接 0 个），但导体到电极 A 的最大跳数下降 39.00%**，属于**累计并联短路**，`phantom_edges=0` 与最小间隙 2 格都检测不到。100 V 等温：R 8.724→5.151 Ω（−40.95%）、I +69.35%、q_Joule 峰值 +186.81%。74556 格 D8 外体素中 18628 格来自投影新增；来源是未验证的 8×8 mm 盒包络，官方 D5 下不合法。抽样 12 个真实 local 动作，4 个的修复新增格落入已识别绝缘间隙；`shortcut_flag` 只是继承，投影器不重算短路。

**② 拓扑保护动作（`src/naura_topopt/official_rl/topology_actions.py`）**：新增格禁止落在已识别间隙；桥接原始导体超过 8 跳 → `SHORTCUT_BRIDGE`；体积不等于目标 → `VOLUME_MISMATCH`，一律拒绝而不修复；电极、单连通、最小间隙在动作内验证；拒绝原因逐动作记录。`allow_topology_change` 允许全局拓扑变化但必须通过「新串联路径仍足够长 + 无远距离桥接」验证，未把 `branch_stubs` 编码为唯一形貌。修复了两个真实缺陷：可行起点沿用官方 D5 `envelope` 导致 S1 自身越界；首轮加料点仅限包围盒 6 面，在 207/207/214 步后累计 360 次 `NO_CANDIDATE`。现在合法加料点为导体邻近、非已识别间隙的空隙；只移除冗余表面格且相邻移除格保持 6 邻域间距。

**③ 真实 100 V 新旧动作对照（`reports/v5_topology_probe{,_fixed}.json`）**：修复前后各 3 个显著等体积交换均 `feasible=True`、几何 hash 与电热数值均变化；band1 相对 S1 的最大变化 <0.05%，**不能称为辐射改善**。烟测 6 步：原始动作 1/3 可行，拓扑保护动作 3/3 可行且 step>0 产生新 hash。

**④ 公平对照（`reports/v5_fair_comparison.{json,md}`）**：最终四臂全部完成，同一 S1 起点、同一 0.2 mm 求解格、同一完整 100 V 复评预算（每 run 5 次）。局部随机/原始 SAC/拓扑 SAC 各 400 步；全局搜索因每步约 200 s 采用 5 步、每步复评，PDE 成本另列。step>0 新可行结构：局部随机 **15**、全局搜索 **4**、原始 SAC **2**、拓扑保护 SAC **3**，合计 **24**。局部随机最佳新结构 band1=208.44 W，相对 S1 **+2.06%**（阈值边缘，仍为随机基线）；两个 SAC 臂 band1 均无提升。拓扑臂拒绝 525 次 `DISCONNECTED`、145 次 `SHORTCUT_BRIDGE`、82 次 `MIN_GAP`，证明非法动作被真实拒绝而不是被修复回起点。`branch_stubs`（+8.45%）始终标记为结构化物理扰动，不计为 RL 创新。

复现：

```powershell
Set-Location '.'
& $PY scripts\diagnose_v5_projection.py
& $PY scripts\probe_v5_topology.py 3
& $env:V5_PROBE_OUT='reports/v5_topology_probe_fixed.json'; & $PY scripts\probe_v5_topology.py 3
& $PY scripts\run_rl_experiments.py --config configs\train_v5.yaml --skip-existing
& $PY scripts\run_rl_experiments.py --config configs\train_v5_refine.yaml --skip-existing
& $PY scripts\run_rl_experiments.py --config configs\train_v5_topology_fixed.yaml
& $PY scripts\run_rl_experiments.py --config configs\train_v5_original_full.yaml
& $PY scripts\run_rl_experiments.py --config configs\train_v5_global_short.yaml
& $env:V5_EXP_DIRS='runs\official_rl_train\v5_experiments_topology_fixed;runs\official_rl_train\v5_experiments_original_full;runs\official_rl_train\v5_experiments_global_short;runs\official_rl_train\v5_experiments'; & $PY scripts\analyze_v5_experiments.py
& $PY scripts\build_v5_report.py
```

## 6. DEMO 与正式赛题的区别

> 自第九阶段起，「正式赛题」不再是"待替换的占位配置"，而是**已建成的独立模块** `src/naura_topopt/official3d/`：
> 纯钨 D5×H15、100 V DC、0.1 mm 设计格、体积整数守恒、两波段辐射、44 项数值验收。
> v1–v4 全部为 DEMO，保留作算法与接口的练兵场。下表对 v4 DEMO 与官方模块做逐项对照。

| 维度 | v4 DEMO（第八阶段） | 正式赛题（第九阶段 `official3d/`） |
|---|---|---|
| 维度 | 2D 平面 0.12×0.08 m | **3D 圆柱 D5 mm × H15 mm** |
| 材料 | 铝类 k=180（假设） | **纯钨**，k/cp/ρ_e 温度相关（文献拟合，标 LITERATURE） |
| 边界/热源 | 三 die + 双 Robin 冷板 | **两端面电极，100 V 直流**，真空辐射散热 |
| 体积约束 | 体分上限（不等式） | **严格相等**，整数判据 `n_cells == 296400` |
| 失效判据 | 目标温度 RMSE | 温度上限 3273 K + 蒸发 20% 特征尺度 |
| 设计分辨率 | 2 mm 工作格 | **0.1 mm 官方设计格**，求解网格为整数粗化 |
| 评分 | `OFFICIAL_SCORING_UNVERIFIED` | 同上，且不引用分值得出结论 |
| 状态 | DEMO / NOT OFFICIAL | 三维物理基座已验收；**SAC 已真实训练**（6000/20000 步运行完成，正式 reward 仍为 `None`） |

v4 的替换方式已不再是"改配置"，而是"用 `official3d/` 这个模块"；两者代码互不 import。

## 7. 许可

MIT。MMA 算法为自实现的 CCSA（参考 Svanberg 2002 公开发表方法），未复制来源不明代码。
