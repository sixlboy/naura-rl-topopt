# AGENTS.md — 项目约束（必须遵守）

## 当前阶段状态（第九阶段 + 补充复审 + 三维可视化结束，2026-11-23）

- **权威物理模型（正式赛题）**：`src/naura_topopt/official3d/` — 三维、纯钨 D5 mm × H15 mm、100 V DC、0.1 mm 设计格、体积整数严格守恒、两波段表面辐射、44 项数值验收（**PASS 35 / INFO 9 / FAIL 0**）。
- **权威交付报告（正式赛题）**：`reports/phase9_delivery.md`（交付清单 + 复现命令 + 明确没做的事 + **六个必答问题的数据依据 §6**）；模型与数值见 `phase9_official_model.md` / `phase9_electric_thermal.md` / `phase9_verification.md` / `phase9_evaporation_audit.md` / `phase9_design_space.md`。
- **v4 已降级为独立 DEMO**：`demo_2d_v4_three_die_dual_sink`（18/18 审计 PASS，几何哈希 `f80ff3b6e7746cd1`）**不再是本赛题的物理模型**，仅作算法/接口/测试练兵场；配置、`runs/phase8/`、`reports/phase8_*.md` **均未覆盖**。v3 仍冻结可用（15/15，`09f88b776f9696ad`）；v2 冻结只读。
- **权威 RL 准入判据**：`reports/phase8_rl_admission.md` C1–C5（尺度无关）→ `RL UNNECESSARY`、`sac_authorised = false`。第九阶段追加**三维前置条件**：官方 100 V 电路条件与蒸发公式符号未定前，三维 RL 同样不得启动（见 `reports/phase9_design_space.md`）。
- **第九阶段补充复审（`phase9b`）已交付**：四份专项报告 `phase9_feasibility_review.md` / `phase9_radiation_objective_audit.md` / `phase9_volume_consistency.md` / `phase9_rl_admission_recheck.md`，全部从 `runs/phase9b/*.json` 生成。新增模块 `official3d/audit.py`、`official3d/feasibility.py`、`official3d/phase9b.py`、`official3d/phase9b_report.py`；新增 CLI `p9b-unit/volume/power/radiation/feasibility/dual/mesh/report/all`（9 条）。
- **第九阶段三维可视化（`phase9v`）已交付**：新增模块 `visualization/render_3d.py`（体素表面渲染内核）、`morph.py`（插值 + GIF/MP4）、`field_views.py`（六类场面板）、`phase9v.py`（四个驱动）、`phase9v_report.py`；新增 CLI `p9v-morph/history/fields/html/all`（5 条）。产物 `runs/phase9v/`（`morph.mp4`、`morph.gif`、48 帧、69 张场图、`review.html`）与 `reports/phase9_visualization.md`。
- 全量测试 **200 passed / 1 skipped**（`test_phase9.py` 30 + `test_phase9b.py` 22 + `test_phase9v.py` 33 + 既有）；CLI **64 命令**（p9-* 11 + p9b-* 9 + p9v-* 5 + 原有 39）；无任何正式 SAC 训练被启动。

## 角色分工（硬性约束）

- **Codex / AI 负责**：代码开发、模块修改、单元测试、低成本数学测试、文档维护、CLI 与配置。
- **用户负责**：正式强化学习训练、长时间 COMSOL 仿真、大规模数据生成、全量对照实验——**必须由用户本人在 PowerShell 中手动启动**。
- Codex **不得**自行启动或恢复正式训练/昂贵仿真；只允许短时间单元测试、小型数学测试和极低成本集成测试。

## 数据与诚信规则

1. 不得编造实验结果，不得生成伪装成 COMSOL 结果的随机数据。
2. 所有自带几何/材料/边界均为 `DEMO / NOT OFFICIAL`；官方尺寸、材料常数、评分阈值不得猜测。
3. 评分细则状态：`OFFICIAL_SCORING_UNVERIFIED`（2026-07-02 官方曾调整）。
4. 功能未完成时明确标记 `PARTIAL` 或 `BLOCKED`，不得用空实现宣称完成。
5. 快速热求解器不计算应力/位移；应力由独立的热–结构 FEM（`physics/mechanics.py`）在需要时计算，均有 DEMO 标记且未高保真验证。未计算指标一律 `None` + `UNKNOWN`，绝不伪造数值。
6. COMSOL 接口：检测到非标准补丁目录时**仅报告授权状态不确定（UNVERIFIED）**；绝不修改许可证、破解、调用补丁或绕过授权。MPh 缺失 → 接口 `BLOCKED`，不伪造返回值。
7. STEP 导出无 CAD 内核 → `BLOCKED_CAD_EXPORT`，不把 STL 改扩展名。
8. **统一评价协议**：所有候选必须用 `physics/evaluation.py::UnifiedEvaluator` 在固定 `p_eval=p_k`、`beta_eval=projection_beta` 下评价；禁止用延续阶段中间 p 的目标值跨阶段比较或排名（历史 11 K vs 43 K 错误）。
9. **可行性与奖励分离**：`final_feasible` 必须由 thermal/mechanical/manufacturing 三状态合成；`THERMAL_ONLY` 结果只能 `UNKNOWN`，不能 PASS；奖励再高也不能覆盖硬约束违规。
10. 二值化实体必须做真实的 PDE 重解（`evaluate_binary`），不得复用连续场或优化阶段结果。
11. **实体优先**：最终优化收益必须按可制造二值实体（`binary-study` 的 Repaired 设计）的统一评价报告；连续密度 RMSE 仅作诊断，禁止对外当作最终收益（第三阶段 `reports/binary_structure_loss.md`）。
12. **SAC 诚信**：无真实训练 checkpoint 时，benchmark 的 SAC / SAC+MMA 必须标 `UNTRAINED` 并 SKIP；Random Search 是独立基线，绝不用随机搜索结果冒充已训练策略。hybrid 的随机候选同样标注 origin，不冒充 trained-SAC。
13. **算法身份**：当前 MMA 是单侧固定渐近线 CCSA 变体，报告/文档不得称其为"标准 MMA"；`mma_verification.py` 的双侧 MMA 仅为验证 oracle，不接入生产。
14. **慢速网络**：torch wheel 安装只允许一次 `--timeout 60 --retries 2` 尝试，失败转离线 wheelhouse，禁止无限重试；Codex 不代下载、不代装、不代跑训练。
15. **跨体积禁止排名**：Full Solid / Volume-Matched / 优化设计的材料体积不同，只能分别报告；不得把"多加材料"解释为布局优化收益（`reports/phase4_baseline.md`）。
16. **实体方法身份**：`topology/beso.py` 必须标为 BESO-inspired Bidirectional Discrete Search（热伴随灵敏度），不得冒充经典刚度 BESO；`robust.py` 三投影必须来自同一设计场，阈值顺序与真实体积顺序需测试验证。
17. **实体 RL**：`train-rl` 默认使用 `rl/solid_env.py`，奖励必须来自二值实体真实 PDE；机械未求解记 `UNKNOWN`，不自动 PASS；train/validation/unseen 工况冻结且不得泄漏。
18. **混合与图表**：`hybrid --solid` 在无 checkpoint 时 SAC 轨返回 `UNTRAINED/BLOCKED`，Random Search 独立留档；无 COMSOL 时结果标 `DEMO_FEM_ONLY`。未训练 SAC 不得生成奖励/性能曲线，缺失数据必须 `DATA UNAVAILABLE`。
19. **第五阶段审计结论（已被第六阶段作废）**：当时报告"Original 是当前 DEMO 几何下最优可行二值实体（RMSE 33.40K，体分 0.1111）"。第六阶段查明其成因为①顶面对流边界因 `np.flatnonzero` 索引错误从未生效、②v1 几何 3.2 mm 固定环在粗网格下碎裂。**新结论见第 22–40 条；第 19 条仅作 bug 溯源记录，不得再引用其结论。**
20. **体分匹配口径**：Volume-Matched 必须匹配"优化二值设计"的全场体分（≈0.28），不得与 Original（0.1111）同构造；体分是**上限约束**非等式，A 类（等体分布局）与 B 类（同上限完整设计）实验分开排名、不混排。
21. **SAC 奖励参考**：`solid_env.J_reference` 必须是真实 Original **二值**实体的目标值（nominal≈33.4K），不得用连续场（43K）虚高参考；必须能从 Original 起点训练并保留 episode 中最优可行结构（`get_best_feasible`）。无 checkpoint 仍保持 UNTRAINED。
22. **对流边界必须落在顶行**：`HeatSolver` 的 `conv_idx` 必须由 `idx[-1,:].ravel()` 得到。**禁止**用 `np.flatnonzero(idx[-1,:])`（返回切片内偏移，会落到第 0 行 Dirichlet 行，使对流恒为 0）。`physics.legacy_convection_row0: true` 仅用于复现历史 bug，默认必须 `false`。回归测试：`test_phase6.py::test_convection_is_on_top_row`、`test_phase5.py::test_phase6_convection_bug_explains_original_dominance`。
23. **网格比较必须用嵌套族**：跨网格结论只能在 `nx-1` 为 20 倍数、`ny-1` 为 14 倍数的族（21×15/41×29/61×43/81×57/121×85/161×113）上做，保证粗节点是细节点子集、物理掩膜一致。**禁止**用分数窗口构造的任意分辨率做"加密收敛"论证（21×15 vs 41×29 的 28.7 K 即此类错误）。
24. **体热源必须面积加权**：`sum(q) = q'''·A_rect·t`，与网格无关（实测各级恒为 0.137143 W）。禁止按节点计数累加（会产生 12.4% 的载荷漂移）。
25. **评估面必须在材料界面上**：目标函数评价面必须同时满足 `in_fixed_solid > 0` 或与设计域相邻（`eval_surface_adjacent_to_design`）。v1 的"空腔内评估线"不可作为优化目标，任何基于它的结论无效。
26. **目标函数选择**：默认用 `objective = mean`（= `J_excess` + 300 K = `R_th·Q`）。`rmse` 只在 `target_T` 有物理依据时使用，且必须同时报告最优体分数随 `target_T` 的翻转区间；`std` 仅在评估面为低导热表面时有效（v2 芯片面 std 仅 0.011 K，动态范围 0.0076 K，不可用）。
27. **收益归因必须分离"连通性"与"布局"**：报告优化收益时必须同时给出 `layout_headroom`（1 鳍→最优鳍）与 `connectivity_gain`（空→最优鳍）。当前 v2 模型为 3.30 K vs 64.66 K（95% 来自连通性），**禁止**把"加材料/连通"的收益描述为"拓扑优化收益"。
28. **v2 模型声明**：引用 `demo_2d_v2` 结果时必须标注：顶置冷板 Dirichlet、对流关闭、Q=0.137143 W、网格 61×43（离散不确定度 −1.02%）、`k_solid/k_void=900`。绝对温度必须带网格标注，Δ 值优先于绝对值。
29. **RL 投产准入判据**：启动正式 SAC 前必须逐条核对准入判据。**当前有效版本为 `reports/phase8_rl_admission.md` 的 C1–C5（尺度无关，比值/分数/时间）**；第七阶段的 `reports/phase7_rl_admission.md`（v3 尺度）与第六阶段 `reports/phase6_delivery.md` §0 Q4 均降为历史记录。第八阶段结论：C1 PASS、C4 PASS、C2/C3/C5 FAIL → 判定 `RL UNNECESSARY`，`sac_authorised = false`。**不得以"继续推进""代码已实现"为由跳过判据直接训练。**

## 第七阶段新增规则（v3 / 可靠基准 / RL 准入）

30. **v2 已冻结，不得覆盖**：v2 的配置、几何、物理、求解器、掩膜、各方法最优结构、日志与版本哈希冻结在 `runs/p7_probe/frozen/v2/<tag>/`（只读，`MANIFEST.json` 存逐文件 sha256）。**禁止**用 v3 的任何产物覆盖 v2 目录，也禁止修改冻结文件；需要新的 v2 结果时另建目录。
31. **体热源功率必须网格不变**：v3 每个热源组的权重必须由 `power_weights()` 按**该网格上该组的节点数**分配声明功率（`w = P_die / (q·cell_area·n_die)`）。**禁止**让源节点权重恒为 1.0 —— 实测会导致注入功率随网格漂移 52 %（`3.60 → 1.73 W`），使"网格收敛"变成假象。四级网格必须逐位相同 `1.5000000000 W`。
32. **物理掩膜必须由晶格复制，禁止按坐标逐网格重判**：v3 的 `design / fixed_solid / fixed_void / source / cold / eval_surface / clamp` 一律通过 `replicate_lattice()` 由 `31×21` 晶格节点精确复制。**禁止**在每级网格上按 `x,y` 范围重新推导掩膜（会使同一几何在不同网格得到不同节点集合、实体体积随网格变）。审计 V6 硬校验六掩膜 × 四网格逐位相等。
33. **体积换算不得混用单位基**：`volume_cap_full()` 必须返回**全场节点口径** `(n_fixed + cap·n_design)/n_nodes`。**禁止**用面积比或设计域口径直接返回（历史 bug 返回 `1.096 > 1`，导致 `UnifiedEvaluator` 的体分约束被**静默关闭**，全实体被判 PASS）。当前 `volume_max = 0.3397`，`H11-full-solid`（体分 1.000）必须判 FAIL。
34. **启发式必须 0 PDE 生成、但在评价网格上评分**：`topology/heuristics_v3.py` 的规则族只能由解析规则生成，**禁止**调用 PDE 搜索；但"最优规则"必须在**与优化器相同的评价网格、相同体分、相同评价器**上选出。**禁止**在较粗的搜索网格上选最优规则（实测会使 `layout_gain` 从 `0.383 K` 虚高到 `2.36 K`）。
35. **`layout_gain` 必须给出自身误差棒**：报告"优化器优于规则"时，必须同时给出 `layout_gain_K`、`numerical_uncertainty_K`（**被比较的那一对设计自身**的差值 Richardson 误差，不是全场最大误差）、`gain_to_uncertainty_ratio`。`ratio ≤ 2` 时**必须标记 INCONCLUSIVE**，不得宣称确定优势。v3 当前 `0.3831 / 0.0091 = 41.96 → RESOLVED`，但**相对收益仅 7.1 %**，必须同时报出相对值。
36. **`R_th` 与 `J_hotspot` 是同一目标**：`R_th ≡ J_hotspot / Q_total`（v3 `Q = 1.5 W`）。**禁止**把二者当作两条独立证据互相印证。引用 `R_th` 时必须显式声明 `T_ref` 的取法（v3 = 工作表面最大温度节点），且 mean/max 分开报告。
37. **不得为制造收益而调物理问题**：**禁止**为放大 `layout_gain` 而调整 `k_solid/k_void`、削弱启发式基准、反复改障碍位置让某算法胜出、按测试集改奖励、改网格/阈值放大差异、把连通性收益包装成布局收益。若收益仍小，**必须如实报告"当前物理问题不需要复杂强化学习"**（v3 即此情形）。要提高收益必须是**物理问题真的变了**（更多独立热源、更长导热路径、更低对比度），而不是评价方式变了。
38. **训练环境必须与评价环境同一个物理问题**：v3 未接入任何 env 前（`solver_from_config()` 仍构造 v1 几何），`train_eval_consistency = FAIL`，**不得启动训练**，也不得用 v1 env 的训练结果宣称 v3 的性能。接入后必须新增"训练目标 == 评价目标"的回归测试。
39. **绝对温度必须带网格与误差标注**：v3 收敛为一阶（`q ≈ 1.1`），成因是离散体积的 `O(h)` 周长项（粗网格材料多 `3.57 %`，对全部设计同向）。引用绝对温度时必须标注网格与 `0.008–0.054 K`（`0.31–0.61 %`）偏差；**Δ 值优先**，且必须对照该对设计自身的误差棒（跨形状对 `0.098 K`、同体分近形对 `0.0091 K`）。
40. **`v3-audit` 是硬门槛**：任何基于 v3 的新结论，前置条件是该命令输出 `PHYSICALLY SOUND for the 15 audited invariants`（15/15）。审计 FAIL 时**不得**继续出基准或准入结论，应先修物理。几何/模型/网格版本哈希变化时必须重跑审计。

## 第八阶段新增规则（v4 / 多工况 / 鲁棒 / 准入）

41. **冷源切换只能通过真实边界参数实现**：v4 的冷板是 Robin 组，`g_total = h·A_wall`，`h` 是工况参数。**禁止在不存在冷却接口的位置施加固定温度**；`h = 0` 的含义是"该侧不施加任何边界"，而不是"施加一个高温固定点"。全模型不得出现 Dirichlet 钉点（`v4-audit` W1 强制）。
42. **`Σg = h·A` 必须网格不变**：`g_total` 按该面节点数均分到每个节点，因此 `sum(g)` 在任意网格上恒等于 `h·A`，每个节点的值随加密而**下降**。逐节点 `h·hy·t` 会让冷却面积随节点数增长，在细网格上静默削弱冷源 —— 与 v2 的功率 bug 是同一类错误。
43. **位置变化与功率变化不得混在同一实验里**：A 族只改空间分布（总功率恒定），B 族只改总量（空间分数恒定），C 族只改冷源（负载恒定）。把 A 的差异说成"布局效应"、或把 B 的总量差异说成"位置效应"，都是错误归因。`check_families()` 用代码强制这一点。
44. **单点离散插入在谐平均界面上近乎无效**：`k_void` 与 `k_solid` 相差 900 倍，一个孤立实心节点被四周空洞的谐平均界面扼杀，实测 `0→1` 变化 `<1e-4 K`。因此 BESO 类插入排序**必须先做灵敏度空间平滑**（圆锥滤波），否则"最佳插入位置"与死角同分。平滑只影响排序，候选始终用真实 0/1 场评分。
45. **`norm_*` 聚合的子梯度必须作用在归一化值上**：若按绝对目标选最差工况，`norm_max` 会退化成"只优化绝对负载最大的那个工况"（本轮实测退化为 C1-only）。`aggregate` 与 `agg_weights` 必须用同一个归一化。
46. **材料预算必须在删除之后结算**：`room = cap·n_design − (solid − n_rm)`。在删除前结算时，起点已在上限的交换会退化为纯删除（本轮实测 `6.239 → 8.048 K`），而日志看起来像"接受了一次交换"。
47. **左/右差异有实测底噪**：格域掩膜完全对称，但 `floor(k/s)` 复制使最右列只得到 1 个细节点。空设计 A1 与 A2 的差值为 `0.036 / 0.059 / 0.074 K`（60/120/240 cells）。**小于该底噪的左/右差异不得称为真实差异**。曾尝试镜像一致映射并否决（使该差值恶化到 `14.5 K`）。
48. **差值只带差值自己的误差棒**：绝对温度的一阶偏差对两个设计是同向的、大部分相消的。`J_A − J_B` 的不确定度必须取**差值序列**的 Richardson 残差，不得取两个绝对值误差的较大者，也不得把跨形状误差棒用于同体分近形对（L10）。
49. **准入判据必须是比值 / 分数 / 时间**：禁止绝对温度阈值（第七阶段 C2 的 `5 K` 在 v4 上构造性不可达，因为它是在数百 K 的 v2 上标定的）。修订判据时必须在同一轮里保留那些会继续 FAIL 的判据（本轮 C5 仍按实测 `16 ms` FAIL）——只要它们一起被放宽，就说明是在放水。
50. **`sac_authorised` 只能由 `v4-admission` 置为 true，当前为 false**：准入判定 `RL UNNECESSARY`（C1/C4 PASS，C2/C3/C5 FAIL）。任何"先训练看看"的做法都违反本规则，包括低步数试训练。要翻案必须先改物理问题（活跃设计域、昂贵评价、便宜方法够不到的工况族），而不是改阈值。

## 第九阶段新增规则（官方三维电–热–辐射物理基座）

51. **官方数值不得为让算例收敛而修改**：D5 mm × H15 mm、纯钨、**100 V DC**、0.1 mm 设计格、3000 °C 上限属于官方量。`official3d.spec.from_config()` 会对**任何改动**抛错，只有显式 `allow_official_override: true` 的书面敏感性研究才可改，且其输出不得标为官方。
52. **设计分辨率与求解网格必须分开且不得混用**：设计格固定 0.1 mm（体积是整数判据）；物理求解网格必须是设计格的**整数粗化**（majority 规则，保持二值）。**禁止**在非整数倍分辨率上求解（`OfficialSpec.__post_init__` 强制）。当前 0.1 mm 全坯料直接求解（296400 未知量）在本机预算下不可承受，该限制必须如实披露，不得用插值/亚像素密度掩盖。
53. **"体积严格相等"是整数约束，必须投影而不是缩放**：任何公式化外形落到格点都不会天然满足 `n_cells == 296400`。必须用 `voxel.VoxelGrid.match_cell_count()` 做**整数投影**（优先删除外露单元、优先填补凹处，电极单元冻结）。**禁止**把形状整体缩放来凑体积，**禁止**用体分上限替代等式。
54. **三个电阻必须分开报，不得混用**：离散解析解（格式参照，误差应 ≤1e-13）、一维串联解 `Σdz/(σA)`（变截面的下界）、三维 FV 解。**禁止**把闭式 `ρH/A` 或 `1/√(1−a²)` 当作"模型给出的电阻"：实测三维解比一维解高 3–8%，且该差额不随网格消失（是物理，不是离散误差）。
55. **100 V 不可行必须如实判 INFEASIBLE，不得降压强凑**：实心坯料 100 V 焦耳功率 `2.463e8 W` vs 3273 K 辐射容量 `509.2 W`，比值 `2.85e4`。**禁止**私改电压、私自加串联电阻、或把某个低电压解称为官方工况。所有给定功率/低电压算例必须标 `DIAGNOSTIC_NOT_OFFICIAL`。
56. **辐射必须两波段，不得全谱 0.35**：0–3 µm 用 ε=0.35、其余 0.15，靠 Planck 波段分数加权。**禁止**把 `ε=0.35` 用于全谱（高温段高估 1.07–2.29 倍）。**禁止**用"表面局部辐射功率之和"当作有效净出射辐射功率——必须解辐射度方程，并单独给出自遮挡损失。
57. **蒸发公式的符号冲突不得静默"修正"**：官方印 `B = −1.023e5 K`，只有 `+1.023e5 K` 能复现官方图 1。两种来源必须同时保留并列出数值差（`1e29–1e44` 量级），状态 `EVAP_SIGN_UNRESOLVED`。**在官方答复前不得宣布任何绝对寿命或寿命评分可信**；`L_i` 未定义时只给区间，状态 `LIFETIME_DEFINITION_AMBIGUOUS`。
58. **STEP 缺失时不得用改名 STL 冒充**：无 B-rep 内核 → `STEP_BLOCKED` 并给出三条修复路径。**禁止**写 `*.step` 的 STL 内容，**禁止**在报告里写"已导出 STEP"。
59. **三维 RL 的前置条件尚未满足**：`sac_authorised = false` 且 SAC 状态 `UNTRAINED`。除第八阶段 C1–C5 外，还须先解决①官方 100 V 的电路条件②蒸发公式符号。在 100 V 下所有结构都是 OVER_TEMPERATURE，此时训练只会学到"更快烧断"。**禁止**以"物理基座已完成"为由直接启动三维 SAC。
60. **不得为得到指定形貌而调物理或奖励**：本轮明确不追求螺旋/波浪/鳍片等先验形状。桶形族只作为**可解析核验**的测试形状存在，不是设计目标；任何"调参直到出现某形状"的做法违反本规则。

## 第九阶段补充规则（可行性 / 有效辐射目标 / 体积 / RL 准入复审）

61. **全波段净辐射与 0–3 µm 有效出射不得混称**：`P_radiation_all` 是经环境边界统计的**全波段**净输出，官方目标是它的 **0–3 µm 部分**。任何"辐射功率"数字必须带波段标注与统计面。功率必须按 `P_electric = P_radiation_all + P_electrode_conduction + dU/dt + P_other` 逐项分解，`P_other` 是唯一的未建模通道（实测 `1.6e-3–5.8e-3 W`）。
62. **300 W 是诊断工况，不是官方条件**：固定功率实验只能证明"该实验设计下几何不改变辐射总量"，**不得**据此得出"几何无法改善有效辐射"这一普遍性结论（该表述已撤回）。官方 100 V 下功率是**输出**。
63. **单位边界必须显式且被测试**：`ElectricSolution.q_joule` 是 **W/格**，`OperatingPoint.q_joule` 是 **W/m³**；热学求解器入口断言 `q_unit == W_PER_M3`。**禁止**跨层直接传数组。必须保留"错误路径必须不匹配"的积分守恒测试（`sum(q_vol)·1` 偏差应为 `1/h³`）。
64. **四层体积必须分别报并互校**：解析几何 / 设计格体素 / 求解格体素 / STL 签名体积。STL 必须用散度定理算签名体积并**验证水密**（每条边恰被 2 个三角面共享）；签名体积为负说明法线朝内，必须修代码而不是取绝对值。
65. **面积估计器的相位敏感性必须报出**：`raw` 在轴向平面精确但曲面高估、`subcell` 均值准但相位敏感、`coarea` 相位稳但低估。**在 0.5 mm 处 `subcell` 的相位极差达 11.3 % 之前，自遮挡模型不得作为 RL 奖励**；判定为 `BLOCKED_RADIATION_GEOMETRY` 时必须写进报告，不得只写"已实现自遮挡"。
66. **可行性窗口是必要条件，不是可制造性证明**：`R = ρL²/V`、`P = U²/R`、`L_min` 给出的是"是否存在满足温度上限的电阻区间"。**不得**把必要条件通过称为"已构造出可行结构"；`NOT_SOLVED_AS_3D_FIELD` 的设计点必须如实标注，且**不得**把初始圆柱过热等同于整个优化问题无解。
67. **折叠因子与逃逸效率必须实测**：真实蛇形导体的 FV 电阻是 `ρL²/V` 的 `0.87–0.94`（解析式是上界），遮挡逃逸效率在真实三维小块上测得 `0.9164`。**禁止**用 `fold=1.0` 与 `η=1.0` 直接下结论而不声明这是上界；扫描表与设计点必须使用同一套约定。
68. **`OVER_TEMPERATURE` 时不得把迭代温度当温度**：电阻率反馈在 8000 K 中止温度以下没有不动点时，求解器最后一轮迭代的温度（`1e7 K` 量级）**不是温度**，必须置 `null`，只保留 `U²/R(300 K)` 与状态。把发散值写进表格等于伪造物理结论。
69. **粗网格只能做数量级筛选**：`P(0–3 µm)` 的排序在 0.5/0.25/0.2 mm 公共结构上一致，但 **`T_max` 排序在 0.2 mm 翻转**。**禁止**把粗网格评价器当作温度排序或奖励来源；只有通过跨网格排序验证的低成本评价器才可进入 RL。
70. **奖励不得把手段当目标**：提高电阻、降低总功率、提高表面积都是**手段**，只能作为可行性判据。奖励必须由可行性优先 + 100 V + 温度上限 + 等体积与电极固定 + 完整导电路径 + 已验证量构成。

## 第九阶段可视化规则（`phase9v`）

71. **`p9v-morph` 是演示，`p9v-history` 才是历史，两者不得互相冒充**：`morph` 在两个静态结构之间做形状插值，求解器**从未**从 A 走到 B，每帧必须盖 `DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY`，manifest 必须含 `is_true_optimization_trajectory: false`。**禁止**把 morph 的帧称作优化过程、训练过程、设计迭代，**禁止**把 morph 的帧重命名成 `history_*`。
72. **没有真实历史就返回 `BLOCKED_NO_REAL_HISTORY` 且不产出视频**：官方三维问题没有任何被求解器接受过的设计序列，phase 4–8 的历史属于二维 DEMO 模型。**禁止**用 morph 插值、surrogate 记录、二维历史冒充本赛题的历史。一旦本轮判定 BLOCKED，必须**删除上一次遗留的 history 视频**，避免页面把旧视频当成本次结果。
73. **真实历史必须过 schema 校验才允许渲染**：`schema = naura.history/2`（旧夹具 `phase9v.history/1` 仍可读）、`provenance.optimiser` 与 `run_id` 非空、`step` 严格递增、每步带 `solver_status` 且能找回几何（`mask_npy` 或 `structure`）。任一不满足 → `BLOCKED_INVALID_HISTORY` 并列出全部错误；**禁止**"尽力渲染"或跳过不合格的步。帧与帧之间**零插值**，缺步就是缺步。写入侧只用 `visualization/history.py::DesignHistoryRecorder`：每步必须落盘修改前后几何（含 hash）、`reward`、`accepted/rejected`、七状态可行性与 PDE 状态；`best_feasible` **只允许晋升可行设计**；空历史拒绝写文件。
74. **无稳态解不得渲染温度场**：`status != OK` → `T = None` → 占位图 `NO STEADY STATE SOLUTION`（或 `DATA UNAVAILABLE`）。**禁止**用最后一轮迭代温度、**禁止**用插值场、**禁止**留空白图。同理，非 `OK` 工况的 `power_W` / `R_Ohm` / `P_band1_W` 必须写 `null` —— 发散解自带的 `2.46e8 W` 不是功率。
75. **占位图必须保留它替代的那个面板的 `key`**：`NO STEADY STATE SOLUTION` 的 `temperature_cut` 必须仍叫 `temperature_cut`，否则报告和页面会把"缺一个场"读成"少一个面板"，`OK` 计数也会骗人。
76. **两张工况表永远分开**：`OFFICIAL 100 V DC`（功率是输出）与 `DIAGNOSTIC 300 W`（功率是输入）不得合并成一张表、不得互相比较、不得共用一个"功率"列名。诊断图文件名固定加 `_diag300W` 后缀，底部横幅写 `DIAGNOSTIC 300 W (prescribed power, NOT the official input)`。
77. **渲染器的不变量必须被测试**：体素表面必须**水密**（每条无向边恰被 2 个四边形共享），签名体积 `⅙Σv₀·(v₁×v₂)` 必须**逐位等于** `n_cells·h³`（四边拆两个三角形相加）。**禁止**在浮点角点上做面合并（会产生 T 型接缝与开口网格），**禁止**把米坐标直接喂给毫米坐标轴。
78. **切面必须取材料最多的平面，并列时取中点**：折返路径沿某轴填满时所有平面并列，`argmax` 会返回第 0 层——那是夹持面，不是结构。**禁止**用第 0 层切片当"代表性截面"。
79. **离线页面只允许相对路径**：`review.html` 的全部 `src`/`href` 必须是相对路径、正斜杠、且**逐个可解析**到真实文件；**禁止**外链 CDN、**禁止**绝对路径、**禁止** `file://`。页面必须同时写明 morph 是 DEMO 与 history 是 BLOCKED。
80. **可视化不得引入新物理**：本模块只调用 `official3d` 既有求解器，不重定义材料、不改边界、不改电压、不新增虚拟场。可视化解 `h = 0.5 mm` 必须如实标明它不是 0.1 mm 设计分辨率；候选结构的体积偏差必须逐项报出。
81. **求解器收敛不等于设计可行**：可行性永远是七个独立状态（`solver/thermal/volume/connectivity/electrode/radiation/overall`），**禁止**用 `op.status == OK` 或任何结构名（如 *feasible*）暗示可行。温度 `T_max > 3273.15 K` 时无论求解是否收敛，`overall_feasibility` 必须是 `INFEASIBLE`；`OVER_TEMPERATURE`（8000 K 中止）是"已证明无稳态解"，判 `VIOLATED` 而不是 `UNVERIFIED`；辐射可信度是目标量属性，不参与可行性门槛。0-D 集总温度与三维 `T_max` 不可同精度比较。
82. **体积两套口径必须分开标注**：体积约束在 **0.1 mm 设计格**（官方 296 400 格 = 296.400 mm³）上生效；`h = 0.5 mm` solve 格是另一种离散化（同名义形状差 ~10%）。任何表格、manifest、页面里的体积必须注明是哪套格；**禁止**拿 solve 格数除设计格数当"体积偏差"。
83. **morph 帧必须标 `DEMO / UNCONSTRAINED INTERPOLATION` 且带逐帧体积**：中间帧不是设计候选也不是任何约束下的演化；manifest 每帧写 `volume_mm3` 与对官方 296.400 mm³ 的偏差，端点用几何 hash 与真实输入比对（`endpoint_check`），不守恒（中段超端点 55%）必须声明。
84. **9b 与 9v 的数值差异必须归因，不许抹平**：`R_9b = 3.774 Ω`（0-D 均匀丝：`rho(T_limit)`、解析体积、最优折返长度、fold 因子）与 `R_9v = 3.034 Ω`（0.5 mm 三维场解：真实路径、体素体积、随 T(x) 逐格电阻率）来自两种模型，`p9v-audit` 把比值分解成四个命名因子且残差为 0。**禁止**为了让两数一致而修改任一侧的物理参数或网格。

## 第九阶段真实搜索规则（`phase9s`）

85. **真实搜索不得预设目标形貌**：从官方实心圆柱出发，只允许通用三维材料动作（局部增删、成对交换、连通小组重分布）；**禁止**用螺旋、折返、线宽、间距或任何目标 mask 控制搜索。`moves3d.py` 每一步必须保持电极 `fixed` 不动、六邻域单连通；`swap`/`redistribute` 必须严格保持整数格数。
86. **八项评价必须分开，求解收敛不是可行**：`design_eval.py` 分别给出 solver / electrode / connectivity / equal-volume / steady T / transient T / radiation / lifetime 八项裁决与 overall。**禁止**把 300 W 诊断解的温度写成官方 100 V 的温度；**禁止**把 `status=OK` 标为可行；等体积必须在 0.1 mm 设计格上按整数**等式**判，不是上限、更不是 0.5 mm solve 格。
87. **未验证目标不得进入奖励**：辐射 `BLOCKED_RADIATION_GEOMETRY`/`UNVERIFIED` 与寿命 `UNVERIFIED` 时正式 reward 必须是 `None`；低成本筛选量（等温电场）只能标 `SCREEN_ONLY`，**禁止**把它称为官方奖励或用它宣称满足 100 V + 温度约束。
88. **两级评价：筛选可以便宜，关键候选必须真解**：每个候选先跑真实等温电场 PDE，入选候选必须用完整 100 V 耦合求解器复评（300 W 只作 `DIAGNOSTIC_NOT_OFFICIAL`）。0.5 mm 粗网格**不得**用来判定结构已满足官方要求；精度不足时如实报告候选与剩余验证缺口，不宣称正式可行。
89. **真实历史与演示动画严格分开**：搜索器必须把每个被评价过的结构（含 `accepted/rejected`、动作、前后几何+hash、R/P/T_max、体积、连通、求解状态、PDE 次数、累计成本）写入 `naura.history/2`；`p9s-history` 生成的动画标 `ACTUAL OPTIMIZATION HISTORY`，与 `DEMO MORPH` 在文件名、manifest、页面文案三处分开。**禁止**用 morph 帧冒充优化历史，也**禁止**因重跑 `p9v-all` 把真实历史降级为 `BLOCKED_NO_REAL_HISTORY`。

## 第九阶段全局探索规则（`phase9s2`）

90. **先审计搜索空间再谈生成能力**：必须显式报告 2400 格 solve 格（300.000 mm³）与 296400 格 0.1 mm 设计格（296.400 mm³）的差异、D8 包络的 `ENVELOPE_UNVERIFIED` 假设、局部动作 ≤4 格/步的上限，以及初始件 80 条并联通道（3D excess≈0、测地=直线）这一“并联短路”事实。任何“已形成串联高阻路径”的说法必须有并联通道数与 BFS 测地距离的实测支撑。
91. **全局动作必须原子合法且检测短路**：区域重分布/通路延伸/曲线重连/截面改变/多尺度/隐式场更新必须在**同一个动作内**保持电极 `fixed` 不动、整数格数守恒、六邻域单连通；每步输出 `shortcut_flag`，并联通道数上升即 `SHORTCUT_INTRODUCED`。`helix_test` / `serpentine_test` 只能作为表达能力测试，**禁止**作为搜索目标或默认动作。
92. **代理温度必须用真实求解器**：**禁止**用 `V²/R_cold`（300 K 等温功率）代入辐射平衡得出数万 K 的伪温度；低成本热代理必须来自真实 300 W 诊断 PDE 并标 `SCREEN_ONLY`，绝不能写进官方温度或奖励。可行性顺序固定为：电极→连通→等体积→等温 R→300 W 代理→100 V 真解。
93. **四项 best 必须分开且不得伪造可行**：历史须分别保留 current / accepted current / best SCREEN_ONLY / best physical feasible。**禁止**把等温 R 提升称为官方目标改善；没有 100 V 全门槛通过的候选时 `best_feasible` 必须为 `None`。SAC 连续动作（RBF / 局部基 / 隐式神经场）只做接口测试，动作参数、实体化 hash 与修复影响必须落盘，不同动作退化成同结构必须如实报告比例。全局动画标 `ACTUAL GLOBAL SEARCH HISTORY`，与 `ACTUAL OPTIMIZATION HISTORY`（局部）和 `DEMO MORPH` 三者分开。

## 第九阶段设计格与三级筛选规则（`phase9s3`）

94. **四种分辨率必须分开记账**：0.1 mm 设计格生成并验证全部候选；0.5 mm 粗格只做快速筛选；0.2 mm 验证格解析间隙；0.1 mm 高精度格在当前直接 LU 下 >300 s，标 `BLOCKED_COST`。**禁止**把粗格电阻当成设计格结论，也**禁止**把解析圆柱体积与光栅离散体积写成同一个数。
95. **粗化必须先证明拓扑等价**：逐粗格界面计数设计体素的真实面对面接触，`phantom_edges>0` 或连通块/电极变化即 `VETO`，该候选不得用粗格电阻排序。最小间隙只是告警量，不是捷径判决；判决只依据实测拓扑变化。
96. **高电阻来自长细路径而非预设形貌**：允许以随机游走窄通道 + 端部储料保持 0.1 mm 格数守恒的通用收缩修复；**禁止**把螺旋/蛇形模板设为默认动作或搜索目标。规则串联结构只能是 `DIAGNOSTIC_ONLY_NOT_RL_RESULT_NOT_OFFICIAL` 基准，不得宣布满足官方要求。
97. **三级筛选与升格纪律**：L1 设计格几何、L2 守卫后真实 PDE、L3 入选候选真实 100 V 耦合复评，逐级记录耗时与 PDE 次数。**禁止**把 `SCREEN_ONLY` 电阻或 300 W 诊断代理升格为官方温度/可行；没有 100 V 全门槛通过时 `best_feasible` 必须为 `None`，辐射/寿命未验证时 reward 必须为 `None`。

## 官方强化学习统一系统规则（`official_rl/`）

98. **唯一配置与三分离**：全部求解、奖励、评分、报告共用 `official_rl/problem_spec.py` 的单一 `official_problem_spec()` 实例。官方正式评分、连续工程优化目标、RL 辅助学习信号三者分别记录，禁止混用；评分器永远带 `SCORING_VERSION_UNVERIFIED`，未验证输入一律 `BLOCKED` 不给分。
99. **信号即真相**：所有物理量包成 `Signal`（value/unit/source/fidelity/converged/valid/uncertainty/mesh_hash/physics_hash）。不可靠数据必须掩码（`valid=False, value=None` 带原因），非有限值禁止标记 valid；`SURROGATE_PREDICTION` 永不写入 `official_*` 字段，真实求解失败（FAILED）不可被代理预测覆盖。
100. **UNDEFINED_BASELINE 不可替代**：初始 100 V 圆柱无有效稳态时，辐射改善率分母保持 `UNDEFINED_BASELINE`，禁止取任何 300 W 诊断结果当官方分母；体积三口径（解析 294.524 / 设计格 296.400 / 粗格 300.000 mm³）分开记账，CAD 解析等式未验证前不宣布体积守恒。
101. **约束奖励不可抵消**：训练奖励可行性优先——任何物理约束违反时奖励只含约束成本，性能加分只存在于严格可行区；几何硬约束靠动作投影保证。正式 reward 在辐射/寿命未验证时保持 `None`。注意：旧表述"拉格朗日乘子只增不减"已被规则 107 的约束 SAC 修正取代——乘子必须按 `λ←[λ+η(Ĵ_C−d)]₊` **可增可减**（见 `constraint_sac.py`），本条以 107 为准。
102. **训练闸门**：`orl-train` 无 `--launch`（用户显式启动）必 BLOCKED；课程 C/D/E 在 100 V 温度、L4 辐射、蒸发寿命验证前被闸门拒绝正式启动（代码与接口仍完整交付）。torch 缺失时网络与 SAC 全部如实 `BLOCKED_NO_TORCH`，numpy 接口探针（掩码监督/梯度校验）不是训练。任何测试输出不得写成"优化有效"，环境每步的真实 L0/L1 物理标注 `SCREEN_ONLY`，历史记录候选几何且 hash 唯一。
103. **本轮训练授权（2026-11-23，取代旧禁令）**：用户任务书明确授权 agent 自行启动三维 SAC 训练、数据采集、物理仿真与重复实验，此前"正式训练必须由用户手动启动 / 禁止 Codex 启动 timesteps ≥ 数千"的限制在本轮**撤销**。授权不放宽任何物理口径：官方电压 100 V、3000 °C 上限、材料物性、等体积约束一律不得修改；`OVER_TEMPERATURE` 与辐射/寿命 `UNVERIFIED` 时正式 reward 仍为 `None`，官方评分仍不产出。训练必须落真实 telemetry、真实 checkpoint、真实 100 V 耦合复评，"官方可行结构数"只能由真实求解结果统计，不得硬编码为 0 或据旧结论代填。
104. **训练历史可抽样但不可插值**：完整逐步记录在 `telemetry.jsonl`；0.1 mm 掩码 960 KB/帧，动画历史允许按固定 stride 只存**真实**的几何变化步（`history_sampling` 必须写明 stride 与策略）。**禁止**插值、**禁止**用 morph 帧补洞、**禁止**把抽样历史说成逐步历史。抽样历史仍须通过 `naura.history/2` 校验且 step 严格递增。
105. **监控真实性**：`official_rl/monitoring.py` 必须直接由 `TrainingRunner.run()` 喂真实步/更新/求解/评估数据；终端指标缺失显示 `N/A`，禁止用 0 代替缺失、禁止伪造 Episode/Reward/Q/GPU。TensorBoard 六组（rollout/eval/train/exploration/physics/system）的横轴必须在 `monitor_config.json` 写明（环境步或梯度更新）。独立评估必须隔离环境、信号对象、经验池与归一化统计，不执行梯度更新；其 `success_rate`/`physics_feasible_rate` 仅是 `SCREEN_ONLY` 代理定义，**禁止**冒充官方 100 V 可行性。恢复训练时聚合日志与评估记录必须去重。
106. **本轮监控补充任务的范围（2026-11-25）**：正式长程训练与恢复由**用户手动启动**，agent 只做监控集成、短程（2–8 步）验收、文档与命令交付；不得自行启动或恢复长程训练。规则 103 的授权仅针对此前那一轮训练任务。
107. **基于物理推导修正 SAC 的正式任务（2026-11-25，取代 106 的范围限制）**：用户新任务书再次明确授权 agent **自主启动**训练、物理仿真与多随机种子对照，无需再询问。规则 106 的"长训由用户手动启动"范围限制在**本轮撤销**；物理口径仍受 55/68/87/98 约束（100 V、3273.15 K、钨物性、等体积不变，正式 reward 保持 `None`）。本轮算法修正为强制口径：①PBRS 必须 `r'=r+γΦ(s')−Φ(s)`，γ 与 SAC 一致，Φ 有界/归一化/版本冻结，terminated 时 Φ(s')=0、truncated 保留，重复/无效动作显式不给 shaping；②PBRS 开启时旧 3.774 Ω 冷态电势必须从密集基础奖励移除（`TrainingSignal.internal_shaping=False` → `screen_R=0`），PBRS 是唯一电阻势；③约束 Critic 独立、目标不含 reward/entropy、λ 可增可减、基于当前策略成本估计更新；④真实物理多任务由 `use_physics_aux` 真正门控，只有可信真实标签参与梯度，无留出集时**禁止**宣称预测增益；⑤100 V 瞬态四类状态（确认超温/右删失/求解失败/稳态可行）不得混为一类，右删失≠稳态安全。Model A/B/C 公平对照必须同预算/同物理/同课程，改进模型 ≥3 种子，结论按种子分布判定，禁止单次偶然结果当统计结论。

108. **课程公平性（2026-11-25 实测修正）**：密集学习信号的**阶段权重必须跟随环境的课程阶段**，`signal.set_stage(stage, STAGE_WEIGHTS[stage])` 对**所有** `is_rl` 方法生效。历史上只有 `sac_full` 推进信号阶段，导致 `sac_pbrs` / `sac_physics` 全程 2000 步停留在 `A_geometry_capability` 权重（`screen_R=0`、`thermal=0`），基础奖励里完全没有电学项与热学项——A/B/C 对照因此不是同课程，修正模型也被严重削弱。**禁止**再按方法名分支课程推进；Model A 的数值行为必须保持不变（`set_stage(stage)` 本就默认取 `STAGE_WEIGHTS[stage]`）。
109. **辅助标签条件化（2026-11-25 实测修正）**：辅助头的回归目标必须是**良态**的。实测原始开尔文温度标签使 MSE ≈ 5.0e6，而跨设计的几何相关方差仅 ≈ 1.9e2（偏移/信号比 ≈ 2.6e4），梯度 99.99% 浪费在"预测平均温度"上。温度标签一律使用**冻结的仿射可逆标度**：绝对温度 `(T_K − 300 K)/1000 K`，温度离散度 `T_std/1000 K`（离散度本身零基准，不得减环境温度）。该标度只改变内部辅助头的回归条件，**不得**触碰物理、官方 100 V、3273.15 K 上限、材料物性、体积约束与正式 reward；标签信息量不变。标度版本号 `aux-temp-scale-v1` 随配置冻结。
110. **修正模型分代留痕（2026-11-25）**：算法或超参修正后**必须**新开实验目录重跑，保留旧 checkpoint/旧结果不得覆盖（见 107 的分代口径）。v1（`sac_pbrs` / `sac_physics`）因 108 的课程缺陷与 109 的标签条件问题而**作废**，仅作透明性展示，不进入五问判定；v2（`sac_pbrs_v2` / `sac_physics_v2`）才是进入判定的修正模型。判定必须同时给出 v1 对照数值，说明结论是否受修正影响。
111. **判定规则与代码必须一致（2026-11-25 实测修正）**：`scripts/analyze_corrected_experiments.py` 的五问 verdict 由真实分布计算，判定代码必须严格实现其 `rule` 字段文字：Q1 只有**进入判定的修正分代**（`PRIMARY_IMPROVED`）中某模型**同时**提高合法动作率与去重几何数才 `SUPPORTED`，仅一项提高为 `PARTIAL_SUPPORT`，都不提高为 `NOT_SUPPORTED`；作废分代不得驱动 verdict。曾出现循环使用 v1 方法名且用 `or` 合并指标、使规则声明的 `SUPPORTED` 分支永不触发的 bug，已修复并有回归测试。每问判定须在证据 JSON 里保留可复核的中间量。
112. **端点斑块坐标顺序（2026-11-25 实测修正）**：`official3d/feasibility.py::boustrophedon` 用 `np.ogrid[:nx,:ny]` 生成斑块时，第一轴是 x、第二轴是 y；变量名写成 `yy,xx` 会把斑块放到 `(cy,cx)`，在非对称端点上直接变成空斑块或错误接触。必须以 `xx,yy = np.ogrid[:nx,:ny]` 计算，并断言 `fixed[endpoint_x, endpoint_y, face]` 为真。该 bug 曾使旧 phase9b 两项测试失败，已加回归测试。
113. **大规模守恒残差的数值容差（2026-11-25）**：芬维面通量求和在 296400 cell 规模的串联路径上给出相对功率残差约 `2.6e-8`，这是正项累加的 `O(n_active * eps)` 浮点误差，不是物理不守恒。允许用 `1e-12 * n_active` 的规模感知上界；`current_imbalance < 1e-10` 和小型基准的严格守恒测试不得放宽，禁止用放宽阈值掩盖真实守恒错误。
114. **条件性物理可行性的分级（2026-11-25）**：D8 外扩包络和端点接触斑块不是官方量。即使该结构在真实 100 V 稀疏辐射耦合下收敛到 3273.15 K 以下，也只能写 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`；官方域仍为 `UNVERIFIED`。固定源快照瞬态与全耦合瞬态必须分开标注；`OVER_TEMPERATURE` 时温度保持 `null`。
115. **每轮结束必须自动出 `final_shape.png`（2026-11-26，用户长期要求，以后无需重复提醒）**：每一次强化学习训练或拓扑优化结束，**必须**自动生成最终最佳结构的三维形貌图 `final_shape.png`，并写入该轮产物目录与最终报告路径。硬约束：①几何必须来自真实优化/验证得到的三维数据（真实 `mask.npy` 或 `VoxelGrid`），**禁止**模拟、插值或虚构；②视角约 45° 等轴测，清晰显示整体形状、孔洞与导电路径，长宽高比例必须正确（`set_box_aspect`，正交投影，不得拉伸）；③标出电极 A/B，浅色背景，结构颜色统一，不做复杂渲染；④图上必须注明结构来源与可行性状态（`SCREEN_ONLY` / `FEASIBLE` / `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`），未通过真实门槛严禁写 `FEASIBLE`；⑤**复用现有 Phase 9v 绘图代码**（`visualization/render_3d.py::draw_solid/mark_electrodes/setup_axes`、`visualization/field_views.py::render_geometry`），禁止开发新的可视化系统；⑥每轮最终报告必须显式给出图片绝对路径。该要求由训练/优化脚本的收尾阶段自动执行，不得依赖用户提醒。

## 环境规则

- Windows 64 位，通过 PowerShell 执行；不修改全局执行策略；不依赖 activate.ps1。
- 核心模块导入不得强制要求 COMSOL 或 torch；缺失时给出明确安装提示。
- 不修改任何已有 PECVD / ICP / 其他 COMSOL 工程。
- 正式任务支持 checkpoint 恢复、超时、异常退出保护、结果可追溯。
- 物理/训练参数一律从 YAML + CLI 覆盖，禁止改源码调参。
- 低成本接口测试（torch 导入、check_env、Actor/Critic 前向、checkpoint 存读）允许；正式 SAC 训练在**本轮授权**下允许由 agent 启动（见规则 103），但必须遵守规则 103/104 的全部物理与记录口径。

## 目录

项目根目录即当前工作区 `.`（未移动已有项目）。
