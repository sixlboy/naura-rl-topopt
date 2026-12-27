# 多起点实体优化与收益归因（DEMO / NOT OFFICIAL）

## 1. 问题与修复

第四阶段单起点搜索（SIMP 硬截断 → BESO）从未尝试 Original 起点，且 BESO 强制成对交换（体积守恒），无法探索不同材料用量。第五阶段新增 `topology/solid_search.py`：

- 5 类初始候选：Original（设计域空）、SIMP-Binary、Random-50%、Random-25%、HeatPath（热流柱启发式）。
- 两种体积模式：`cap`（上限内增删，B 类）/ `fixed`（等体分交换，A 类）。
- 伴随灵敏度增删、固定实体/空洞与热源邻域保护、连通性检查、停滞检测、最优可行设计保留、每步真实 PDE。

## 2. 统一预算实验（21×15，n_iter=10，per_iter=3，volume_mode=cap）

命令：`python -m naura_topopt multistart --config configs/benchmark_quick.yaml --iterations 10 --per-iter 3 --volume-mode cap` → `runs/multistart_20261121_102116/multistart_summary.json`。

| 起点 | 初始二值 RMSE [K] | 最优二值 RMSE [K] | 体分 初→末 | PDE | 可行 |
|---|---:|---:|---:|---:|---|
| **Original** | **33.40** | **33.40** | 0.111→0.111 | 4 | ✓ |
| SIMP-Binary | 43.63 | 37.15 | 0.260→0.219 | 63 | ✓ |
| Random-50% | 43.04 | 36.51 | 0.295→0.251 | 58 | ✓ |
| Random-25% | 35.09 | 35.09 | 0.133→0.133 | 4 | ✓ |
| HeatPath | 43.59 | 43.59 | 0.140→0.140 | 13 | ✓ |

- 成功初始化率 5/5（全部收敛到可行实体）。
- 全场最优可行 = **Original 33.40K**；`improvement_vs_original = 0.0K`。
- 固定体分模式（A 类，`--volume-mode fixed`）结论一致：SIMP-Binary 最优 61.60K（41×29 口径）仍不如 Original；在 21×15 口径同样 Original 主导。

## 3. 收益归因（回答"改善来自哪里"）

| 来源 | 观测 | 判断 |
|---|---|---|
| 初始化 | Original 起点初始即 33.40K，为全场最优 | **主导因素**：好初始直接命中全局最优 |
| 局部搜索算法 | SIMP-Binary 43.63→37.15（−6.48K）、Random-50% 43.04→36.51（−6.53K） | 算法确实改善各起点，但无法跨越物理鸿沟追上 Original |
| 计算预算增加 | 多起点总 PDE=142（单起点 BESO 约 10） | 预算增加带来起点间更好选择，但没有改变"Original 最优"的结论 |

**结论**：本 DEMO 下，收益来自"选择了正确的初始化（Original）"，而非算法本身或预算增加。局部搜索算法对其起点有真实改善（约 6.5K），但改善后的最优仍比 Original 差约 3–4K。这是物理结构（评估面绝热、目标平均偏差主导）决定的，不是实现缺陷。

## 4. 二值化损失是否降低

鲁棒 SIMP 二值 43.428K vs 普通 SIMP+Binary 43.436K（差 0.008K），多起点 BESO 最优仍 43K 量级——**二值化损失未显著降低**。第四阶段连续 31.3K→二值 54.2K 的大幅损失根源（灰区桥接被硬阈值删除 + 目标平均偏差主导）依然存在。本项目坚持"连续密度不作为最终收益"，全部结论基于真实 0/1 实体重解。

## 5. 限制与下一步

- 21×15 DEMO 网格、单种子、短预算；41×29 口径下 Original 62.09K 同样主导（数值随网格变化，结论不变）。
- 官方几何/评分缺失；若官方工作表面位于设计域内且 target 可达，Original 主导结论可能改变。
- 固定最小制造宽度仅由连通性/孤立岛启发式保证。
- 全部结果 **DEMO / NOT OFFICIAL**。正式长预算实验由用户在 PowerShell 手动启动（见 `scripts/phase5_commands.ps1`）。
