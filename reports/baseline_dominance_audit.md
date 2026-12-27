# 原始结构主导性审计：为什么优化结构不如 Original（DEMO / NOT OFFICIAL）

## 0. 结论先行（真实计算，非推测）

在完全相同的几何（21×15）、材料、边界、目标、评价域与统一评价器下复算：

| 设计 | 全场体分 | 二值 RMSE [K] | 平均偏差 bias [K] | 温度 std [K] | 可行性 |
|---|---:|---:|---:|---:|---|
| Full Solid | 0.9873 | 19.872 | −19.872 | 0.003 | FAIL（体积超限，仅物理上界参考）|
| **Original** | **0.1111** | **33.403** | **+33.403** | 0.025 | **PASS** |
| Volume-Matched | 0.2794 | 43.286 | +43.286 | 0.030 | FAIL（孤立岛）|
| SIMP+Binary | 0.2762 | 43.436 | +43.436 | — | PASS |
| RobustSIMP | 0.2508 | 43.428 | — | — | PASS |
| BESO | 0.2762 | 43.134 | — | — | PASS |

**Original 是当前 DEMO 几何下最优的可行二值实体结构。** 所有优化方法在统一二值评价下都不如它。这不是 bug，而是由物理问题的结构决定的（见 §3）。

## 1. 八项一致性核验（全部相同）

`python -m naura_topopt audit --config configs/benchmark_quick.yaml` → `runs/audit_20261121_102115/physics_audit.json`：

1. **几何网格**：21×15，设计域窗口 `[0.20,0.80,0.15,0.85]`，315 节点，117 自由设计节点 — 相同。
2. **固定实体/空洞**：fixed_solid=35（设计窗外圈+热源），fixed_void=4 — 相同，硬掩码写回。
3. **材料插值**：SIMP `k=0.2+(180−0.2)ρ³`，p_eval=3.0 — 相同。
4. **热边界/目标**：底部 300K Dirichlet，顶部对流 h=250/环境 300K，热源 5e5 W/m³，target=320K — 相同。
5. **工作表面**：eval_window `[0.25,0.75,0.90,0.98]`，11 节点 — 相同。
6. **RMSE 定义**：`sqrt(mean((T_eval−320)²))` — 相同。
7. **体分统计**：全场 0/1 节点占比 `mean(binary)` — 相同。
8. **热应力/结构**：统一 2D CST 热弹性 FEM（DEMO 常数，UNVERIFIED），三者都独立重算。

所有设计均由同一 solver 实例真实 PDE 重解，无跨精度/跨口径比较。

## 2. Original 为何用料更少却 RMSE 更低

### 2.1 Original 的真实身份
`original_field` 用均匀密度 `volume_fraction=0.45` 填充设计域。经 η=0.5 二值化后，设计域内所有 0.45<0.5 的节点**全部变为空洞**。因此 **Original 二值实体 = 35 个固定实体节点（外圈+热源），设计域全空，全场体分 35/315=0.1111**。

这一点至关重要：Original 不是"随便给的初始猜测"，而是"设计域不填任何材料、只保留固定导热骨架"的一个**极端但可行**的实体构型。

### 2.2 评估面在物理上不可被优化器触及
审计关键发现（`eval_surface_audit`）：

```
eval 节点 11 个：in fixed_solid=0, in fixed_void=0, in design=0, in free_design=0
Original 在 eval 节点的密度: [0.0]
optimiser_can_modify_eval_surface = False
```

评估面既不在设计域，也不是固定实体——它是**背景空洞区（k=0.2，近似绝热）**。热源在底部（y≈0.006），评估面在顶部（y≈0.074）。热量必须从热源经固定环/设计域传到顶部，但到达评估面后因其为低导热空洞而无法散出，形成热量堆积。

### 2.3 在设计域加材料会让评估面更热（决定性实验）
`design_domain_fill_scan`（只填自由设计节点，固定区不变，真实 PDE）：

| 设计域填充率 | 全场体分 | 评估面均温 [K] | RMSE [K] |
|---:|---:|---:|---:|
| 0.00（=Original）| 0.1111 | 353.40 | **33.40** |
| 0.20 | 0.1854 | 361.77 | 41.77 |
| 0.50 | 0.2968 | 363.20 | 43.20 |
| 1.00 | 0.4825 | 363.32 | 43.32 |

**单调恶化**：设计域材料越多，评估面越热。原因是材料把热源热量高效导到绝热评估面，而评估面无法散热。SIMP/MMA 用体积约束 `vol≤0.45` 且以 0.45 初始化，被迫填入大量材料 → RMSE 从 33.4 恶化到 43.4。

### 2.4 目标由平均偏差主导，不是均匀性
Original：bias=+33.403K，std=0.025K。Full Solid：bias=−19.872K，std=0.003K。**bias 比 std 大 3 个数量级**。RMSE²≈bias²+std²，几乎完全由平均温度偏移决定。因此这实质是一个"把评估面均温调到 320K"的单自由度问题，而非"温度均匀化"问题（详见 `objective_physics_analysis.md`）。

### 2.5 目标不可达性
全场均匀密度扫描显示 ρ≈0.18 时评估面均温≈320K（可达标）——但这要求评估面本身也是材料。评估面不在设计域，优化器无法把它变成材料。**在可行设计域内 320K 结构上不可达**，评估面温度只能在 ≈353K（设计域空）到 ≈363K（设计域满）之间变化，而 353K 最接近 320K → Original 最优。

## 3. Original 是否满足工程约束 / 能否被优化器表示

- **可行性**：统一评价（含 CST 热弹性 FEM）：thermal PASS、mechanical PASS（12.9 MPa < 200 MPa DEMO 上限）、manufacturing PASS（无孤立岛、体分 0.111≤0.45）→ `final_feasible=PASS`。**Original 是合法可行结构，必须保留为正式基准。**
- **可表示性**：优化器的设计域仅覆盖自由节点，Original 在设计域全为 0（ρ=0，在 `[RHO_MIN,1]` 边界内）。理论上可表示；但 MMA 以 0.45 初始化且目标梯度在 Original 二值结构上 90% 设计节点 `dJ/dρ>0`（加材料有害），而 ρ 已在下界无法再减 → **陷入局部最优，优化器不会主动收敛到 Original**。这解释了为何从未"优化出" Original。
- 第五阶段修复：多起点搜索显式把 Original 作为初始候选（`topology/solid_search.py:original_candidate`），使其进入比较。

## 4. Volume-Matched 命名口径澄清（原报告有误，已修正）

- **第四阶段 bug**：benchmark 中 "Volume-Matched Baseline" 与 Original 用同一构造（均匀 ρ=0.45 场），二值化后都变 35 节点骨架，体分同为 0.1111 —— 名为"体分匹配"实为"Original 副本"。
- **第五阶段修复**：`benchmark/runner.py` 改为匹配**优化二值设计（SIMP+Binary）的全场体分** ≈0.28，用可复现随机 0/1 布局。修复后 VolumeMatched 体分 0.2794，与 SIMP+Binary 0.2762 匹配，与 Original 0.1111 明确区分。
- **正确口径**：Volume-Matched 匹配的是"优化实体设计"的材料用量，用于回答"同样多材料、随机放置有多差"（43.29K vs SIMP 43.44K，说明 SIMP 布局几乎无优于随机）。

## 5. 可追溯性

- 命令：`python -m naura_topopt audit --config configs/benchmark_quick.yaml`
- 输出：`runs/audit_20261121_102115/physics_audit.json`
- 物理模型：`heat_fv_v1+thermoelastic_cst_v1`；配置哈希 `demo_2d.yaml=6ba962ee9510c373…`、`benchmark_quick.yaml=edbe8ec47df245b1…`
- 全部结果 **DEMO / NOT OFFICIAL**；官方赛题参数未取得，COMSOL 授权 UNVERIFIED、接口 BLOCKED。

## 6. 下一步（用户手动）
取得官方几何/材料/评分后，用 `configs/official_template.yaml` 重算；若官方工作表面位于设计域内或 target 可达，本审计的"Original 主导"结论可能改变，需重新评估。
