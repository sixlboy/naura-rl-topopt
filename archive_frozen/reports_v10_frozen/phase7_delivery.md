# 第七阶段 · 交付报告

> **DEMO / NOT OFFICIAL** — 全部结果来自自研 2D 有限体积求解器与规则化基准，
> **不构成**官方赛题结论，也未使用 COMSOL。
> 流水线目录：`runs/p7_probe/`（`phase7/*.json` + `figures/*.png`）

---

## 0. 一句话结论

**v3 是一个物理可靠、数值可控的问题，但它是一个"简单启发式几乎就能解完"的问题：
在等体积、同网格、同评价器的条件下，最强规则布局 `5.4426 K`，最强优化器 `5.0584 K`，
真正的布局收益 `0.383 K`（7.1 %），是数值误差棒（`0.0091 K`）的 42 倍——真实但很小。
因此不放行 SAC 训练。**

---

## 1. 五个必答问题

### ① v3 的物理模型是否可靠？

**是，15 项审计全部 PASS。**

| 证据 | 结果 |
|---|---|
| 能量收支（4 级网格 × 3 设计） | 相对不平衡 `< 1.3e−10` |
| 注入功率网格不变性 | 4 级网格逐位相同 `1.5000000000 W` |
| 掩膜是否为晶格精确复制 | 6 掩膜 × 4 网格，与 `replicate_lattice` 逐位相等 |
| 边界位置 | 冷板为右侧全高墙（Dirichlet 300 K）；工作表面 = die 顶面 `y = 12 mm`，与设计域相邻 |
| 热源 | 2 颗独立 die，各 `0.75 W`，`0.9375 W/cm²`，`source_in_design = 0` |
| 导热路径 | 2 颗 die 各自连通冷板；377/377 设计节点可达冷板 |
| 材料界面 | 调和平均（算术平均会高估 225×） |
| 热阻定义 | `R = (T_max − T_cold)/Q`，与报告值逐位一致；mean/max 分开 |

**唯一需要标注的性质**：节点型格式下"由节点定义的区域"的离散体积带 `O(h)` 周长偏差，
粗网格材料多约 `3.6 %`（审计 V7 已披露）。它使绝对收敛为一阶（`q ≈ 1.1`），
但绝对误差只有 `0.008–0.054 K`（≤0.61 %），且对**所有设计同向**，不影响排序。

### ② 不同材料布局是否真的导致显著不同的性能？

**是，但"显著"要分开说。**

固定体分 `0.1512`（57/377 节点）下的性能分布：

```
空设计（无散热体）          8.8717 K
单条细通路线                7.0271 K
两条并行通路                6.8743 K
宽主干                      5.8426 K
阶梯板（规则）              5.4426 K
最优优化器（CMA-ES-RBF）    5.0584 K
全实体（违反体分，仅参考）  2.5991 K
```

- **跨度很大**：`8.87 K → 5.06 K`，同体分下布局选择带来 **3.81 K / 43 %** 的差异。
- **误差界限**：形状差异大的一对，差值不确定度 `0.098 K`；同体分近形的一对 `0.0091 K`。
  同体分分布（`5.06 ~ 5.44`）的间距 `0.38 K` 是误差棒的 **4–42 倍** → **布局差异是真实的**。
- **但方向高度一致**：所有好布局都是同一种形状（贴 die 的板，靠冷墙更厚），
  只有厚度分配不同。有效导热通路数 = 1，实心连通块数 = 1。

**结论**：布局**确实重要**（43 % 跨度），但最优布局的**自由度很低**（1 维厚度分配）。

### ③ 复杂优化是否优于简单启发式？

**是，优势在数值上确定、在工程上很小。**

| | 值 |
|---|---:|
| 最强规则（H8-stepped-slab，**0 PDE**） | 5.4426 K |
| 最强优化器（CMA-ES-RBF，247 PDE） | 5.0584 K |
| 布局收益 | **0.3842 K（7.1 %）** |
| 差值不确定度（该对设计自身） | 0.0091 K |
| `gain / uncertainty` | **41.96 → RESOLVED** |
| 优化器之间散布 | 0.2036 K（5 个方法） |

**没有任何一项"优化器完胜"的迹象**：5 个严肃优化器（CMA-ES / MultiStart-BESO /
SIMP-MMA / Robust-SIMP / BESO）全部挤在 `0.204 K` 区间内，且都只比零成本的规则好 0.18–0.38 K。

### ④ 不同热负载工况是否需要不同布局？

**不需要。**

5 个功率比（`0.25 / 0.5 / 1.0 / 2.0 / 4.0`，扫 16 倍）× 交叉评价矩阵：

```
最大跨工况惩罚      = 0.0465 K   (相对目标 0.78 %)
该惩罚的数值不确定度 = 0.0017 K
统计上是否可分       = 是（0.0465 > 2σ）
工程上是否可分       = 否（0.78 % < 2 %）
最优布局几何差异     = 6 / 377 节点（1.6 %）
→ distinct_layout_needed = False
```

**用一个"错工况"的最优布局，最多多付 0.047 K。** 物理原因：只有一个冷源方向，
功率比只改变"应力往左还是往右"的权重，不改变"必须往右走"的拓扑事实。

### ⑤ 现在是否值得训练 RL？

**不值得。** 逐条核验：

| 判据 | 结果 | 关键数字 |
|---|---|---|
| C1 布局余量 ≫ 噪声 | **PASS** | `0.383 / 0.0091 = 42.0`（阈值 5） |
| C2 非简单规则可解 | **FAIL** | `0.384 K`（阈值 5 K）；相对 `7.1 %` |
| C3 目标在多数节点有梯度 | **FAIL** | `median/max = 0`；**78.8 % 节点低于最大值 1 %** |
| C4 最优布局依工况而变 | **FAIL** | 最大惩罚 `0.0465 K`（0.78 %） |
| C5 评价贵到需摊销 | **FAIL** | 单次 `14.2 ms`（阈值 `1 s`）；预算 ~195（阈值 `10³`） |

**总体：PARTIAL（1/5 通过），`sac_authorised = false`。**

三项结构性检查：

| 检查 | 结果 | 说明 |
|---|---|---|
| 动作空间能否表达好设计 | **能，且不是瓶颈** | 24 维 RBF 空间里 CMA-ES 拿到**全局最优** `5.0584 K`，与最优优化器零差距 |
| 奖励是否来自最终二值实体 | **是** | `use_solid_env = True` → `SolidTopOptEnv`，奖励在二值化 + 连通修补 + 真实 PDE 之后计算 |
| 训练环境 == 评价环境 | **否** | `solver_from_config()` 仍构造 **v1 几何**；v3 未接入任何 env |

最后一条是**必须先补的基础设施**（不属于调参）：把 v3 case 接进环境，否则训练目标
与评价目标不是同一个物理问题。

**为什么即便 C1 通过也不训练**：C3 说明 79 % 的动作维度上梯度为零，
策略梯度只能在噪声上消耗样本；C2 说明收益上限 7.1 %，而 RL 需要 `10⁴–10⁶` 次 PDE；
C4 说明没有工况泛化可学；C5 说明直接用 BESO/CMA-ES 更便宜也更可靠。

---

## 2. 收益分解（第七阶段的核心量化结果）

| 归因 | 收益 [K] | 占比 |
|---|---:|---:|
| 连通性（无路径 → 一条路径） | 1.8445 | 48.4 % |
| 通路数量（一条 → 两条并行） | 0.1528 | 4.0 % |
| 路径宽度/长度分配 | 1.0316 | 27.1 % |
| 规则几何形状（矩形 → 阶梯板） | 0.4012 | 10.5 % |
| **真正的拓扑布局（PDE 搜索）** | **0.3831** | **10.0 %** |
| 合计（vs 空设计，等体积） | **3.8133** | 100 % |

**90 % 的改善可由几何规则解释。** 另外两项独立证据：

- **连通块消融**（顺序无关）：最优设计只有 1 个实心连通块（57 节点），移除它损失全部
  `3.813 K` → **有效导热通路数 = 1**。
- **体分归因**：斜率 `7.95 K / 单位设计域体分`，从 cap 0.10 到 0.30 可换 `1.24 K`，
  比真正的布局收益大 **3.2 倍**。因此所有对比必须体分匹配。

---

## 3. 基准对照（19 个方法，1 mm 网格，体分 cap 0.15）

| 排名 | 方法 | 类别 | `J` [K] | 体分 | PDE | 可行 |
|---:|---|---|---:|---:|---:|---|
| 1 | H11-full-solid | 参考 | 2.599 | 1.000 | 0 | **FAIL**（超体分） |
| 2 | CMA-ES-RBF | 低维 | **5.058** | 0.151 | 247 | PASS |
| 3 | MultiStart-BESO | 离散 | 5.099 | 0.149 | 543 | PASS |
| 4 | SIMP-MMA | 连续 | 5.143 | 0.149 | 45 | PASS |
| 5 | Robust-SIMP | 连续 | 5.218 | 0.138 | 45 | PASS |
| 6 | BESO | 离散 | 5.262 | 0.133 | 724 | PASS |
| 7 | **H8-stepped-slab** | **规则** | **5.443** | 0.133 | **0** | PASS |
| 8–16 | H7 / H10 / H9 / H2 / H3 / H5 / H4 / H1 / H6 | 规则 | 5.83–8.66 | 0.037–0.127 | 0 | PASS |
| 17 | VolMatched-Random | 对照 | 8.786 | 0.149 | 3 | PASS |
| 18 | H0-original | 规则 | 8.872 | 0.000 | 0 | PASS |

规则族共 14 条，全部 **0 次 PDE**，全部在**同一 1 mm 网格**上评分（不因网格选择而受惠）。

---

## 4. 已完成的交付物

| 类别 | 文件 |
|---|---|
| 新模块 | `geometry/demo_2d_v3.py`、`physics/model_v3.py`、`physics/mesh_v3.py`、`physics/audit_v3.py`、`physics/physical_checks.py`、`topology/heuristics_v3.py`、`topology/bench_v3.py`、`topology/layout_v3.py`、`topology/conditions_v3.py`、`topology/freeze_v2.py`、`rl/admission_v3.py`、`visualization/phase7_figures.py` |
| 配置 | `configs/demo_2d_v3.yaml`（完整 v3 场景） |
| CLI | 7 条新命令：`freeze-v2` `v3-audit` `v3-mesh` `v3-bench` `v3-layout` `v3-conditions` `v3-admission` |
| 脚本 | `scripts/render_phase7.py`、`scripts/phase7_commands.ps1` |
| 测试 | `tests/unit/test_phase7.py`（19 项） |
| 报告 | 6 份 `reports/phase7_*.md` |
| 图 | 12 张 `runs/p7_probe/figures/p7_*.png` |
| 冻结 | `runs/p7_probe/frozen/v2/phase7_v2_freeze_v1-4e55aaa720229129/`（只读） |

---

## 5. 本轮修复的 4 个真实缺陷（都由测试或审计发现）

| # | 缺陷 | 症状 | 修复 |
|---|---|---|---|
| 1 | v3 热源权重恒为 1.0 | 注入功率随网格漂移 52 %（3.60 → 1.73 W），"收敛"部分是假象 | `power_weights()`：按该网格上每 die 的节点数分配 `P_die`，4 级逐位相同 |
| 2 | 掩膜按坐标逐网格重判 | 同一几何在不同网格得到不同节点集合；实体体积随网格变 | `_replicate_masks()`：掩膜一律由晶格节点复制，V6 硬校验 |
| 3 | `volume_cap_full()` 单位基混乱 | 返回值 `1.096 > 1` → **静默关闭** `UnifiedEvaluator` 的体分约束，全实体被判 PASS | 改用 `(n_fixed + cap·n_design)/n_nodes`，现 `volume_max = 0.3397`，全实体判 FAIL |
| 4 | `Robust-SIMP` 参数顺序错误 | `RobustSimpOptimizer(geom, solver, cfg)` → `AttributeError`，方法静默缺失 | 改为 `(cfg, geom, solver)`，现已入表（`5.218 K`） |

附带改进：
- 启发式"最优"改在**评价网格**上选取（原在 2 mm 搜索网格上选，会挑错规则）；
- `BESO` 增加可选 `safe_removal`（默认关闭，保持 phase-4/6 行为逐位不变），
  使细路径起点不再因"删一个点就断开"而卡死；
- `Dirichlet` 消元向量化，`241×161` 从分钟级降到 `0.16 s`；
- v2 的两个已知缺陷（对流零换热、功率随网格漂移 36 %）写入冻结诊断，不再被遗忘。

---

## 6. 状态清单

### 已完成

- 七阶段任务 1（v2 冻结 + 8 项诊断 + 回归测试）
- 任务 2（v3 场景、多热源、侧置冷板、机械连接区、障碍区、多通路）
- 任务 3（目标与约束在对照前固定：`J_hotspot`、`R_th` 双定义、5 类约束）
- 任务 4（4 级嵌套网格、不变量、双误差棒、排序稳定性、INCONCLUSIVE 判据）
- 任务 5（19 方法强基准，规则 0 PDE 同网格评分，cap/fixed 两类实验）
- 任务 6（五级收益分解 + 连通块消融 + 体分归因 + `gain/uncertainty`）
- 任务 7（C1–C5 逐条判定 + 3 项结构性检查 + 多工况/BESO 灵敏度诊断）
- 任务 8（12 类图表 + 6 份报告）
- 任务 9（7 条 CLI 命令，全部支持 `--help/--config/--seed/--output/--dry-run/--max-evals`）
- 任务 11（19 项测试，全绿；全量 104 passed / 1 skipped）

### 部分完成

- **多工况**：只扫了功率比与功率倍数；**热源位置切换、冷源左右切换未做**。
  这是 C4 "需要不同布局"唯一可能翻盘的物理方向，标注为未验证。
- **固定体分（A 类）实验**：`--volume-mode fixed` 已实现并可用，但本轮正式表以 cap 类为主，
  A 类只做了抽样验证，未出完整 19 方法表。
- **`R_th` 与 `J` 是同一目标**（`R_th ≡ J/1.5`）：报告已披露，但工程上真正独立的
  "热阻"指标（例如含参考点的结温）尚未建立。

### 阻塞

- **COMSOL 高保真复核**：无许可证 → 全部结果仅 `DEMO_FEM_ONLY`。
- **3D 模型**：未建立，故 C5 不可能通过。
- **`stable_baselines3` / torch 未安装**：1 项测试 SKIP，SAC 代码存在但从未运行。

### 未验证（明确标注，不得当作结论）

- v3 接入 RL 环境后的训练行为（**未接入，未训练**）。
- 热源位置/冷源位置工况族下的布局敏感性。
- 4 mm 最小特征在真实工艺下的可制造性（仅做了规则性检查 `manufacturing`）。
- v2 结论在功率面积加权开启后的变化（v2 已冻结，不再改动）。

---

## 7. 下一步建议（按优先级，均需用户手动启动）

1. **补基础设施**：把 v3 case 接入 `SolidTopOptEnv`（几何、源分组、功率权重、工作表面指标），
   并加一条"训练目标 == 评价目标"的回归测试。这是任何后续 RL 工作的前提。
2. **物理侧再试一次 C4/C3**：增加热源位置切换与左右冷源切换工况族。
   若最优布局仍不变，则这个问题在物理上就"不需要策略"；若变化显著，
   才是 RL 唯一有价值的切入点。**这是唯一值得再投入的方向。**
3. **不做的**：不要为了让 C2 通过而削弱启发式、调 `k_ratio`、改网格或改阈值。
   若要提高布局收益，必须是**物理问题变了**（更多独立热源、更长导热路径、
   更低 `k_solid/k_void` 对比度），而不是评价方式变了。

---

## 8. 复现命令

完整 10 段流水线见 `scripts/phase7_commands.ps1`（每段独立可复制，第 0 段为 `--dry-run` 前置检查）。
最短可跑通路径（与脚本同语义，`$out\phase7\` 是代码内 `_p7_dir()` 的统一写入位置）：

```powershell
$ErrorActionPreference = 'Stop'
Set-Location '.'
$py  = 'E:\Apps\Python312\python.exe'
$out = 'runs\phase7'

& $py -m naura_topopt doctor
& $py -m naura_topopt v2-bench --output $out
$v2bench = (Get-ChildItem $out -Directory -Filter 'v2bench_*' | Sort-Object Name | Select-Object -Last 1).FullName
& $py -m naura_topopt freeze-v2     --output $out --bench-dir $v2bench
& $py -m naura_topopt v3-audit      --output $out     # 期望 15/15 PHYSICALLY SOUND
& $py -m naura_topopt v3-mesh       --output $out
& $py -m naura_topopt v3-bench      --output $out
& $py -m naura_topopt v3-layout     --output $out     # 期望 RESOLVED, ratio ≈ 42
& $py -m naura_topopt v3-conditions --output $out
& $py -m naura_topopt v3-admission  --output $out     # 期望 PARTIAL, sac_authorised = false
& $py scripts\render_phase7.py --dir "$out\phase7"    # 12 张图
& $py -m pytest tests\unit\test_phase7.py -q
```

可选的变体实验（不在最短路径内）：

```powershell
& $py -m naura_topopt v3-bench      --output $out --volume-mode fixed           # A 类：全部方法强制等体分
& $py -m naura_topopt v3-bench      --output "$out\ratio4" --power-ratio 4.0    # 另一负载工况
& $py -m naura_topopt v3-conditions --output $out --ratios 1.0 2.0 8.0 --scales 1.0
& $py -m naura_topopt v3-mesh       --output $out --designs runs\x\design_CMA-ES-RBF.npy
& $py -m naura_topopt v3-conditions --output $out --full-budget                 # 约 5× 慢
```

全部结果标 `DEMO / NOT OFFICIAL`。**没有任何正式 SAC 训练被启动**，`train-rl` 未被调用。
