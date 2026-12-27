# BESO / 双向离散搜索验证（DEMO / NOT OFFICIAL）

## 算法身份与来源

- 标识：**BESO-inspired Bidirectional Discrete Search (thermal adjoint sensitivity)**，不冒充经典刚度最大化 BESO。
- 模块：`src/naura_topopt/topology/beso.py`；命令 `beso`；运行 `runs/beso_20261120_205505/`。
- 配置：`configs/benchmark_quick.yaml`（21×15），`iterations=6`、`exchanges=3`、p=3.0、filter_radius=2.0。
- 灵敏度来自本项目热传导目标的伴随梯度 `dJ/dρ`（含 `k=ρ^p` 链式项）并经密度滤波；删除选择 `argmax(dJ/dρ)`（移除伤害最小），添加选择 `argmin(dJ/dρ)`（添加收益最大）。**未**套用结构刚度 BESO 的经验公式。

## 实测结果

| 指标 | 值 |
|---|---:|
| 初始二值 RMSE | 43.4361 K |
| 最优二值 RMSE | **43.1341 K** |
| 真实改善 | **0.3020 K（0.70%）** |
| 设计域固体节点（体积） | 0.2762 → 0.2762（严格守恒） |
| 接受的成对交换 | 3 对 |
| PDE 调用 | 10（含灵敏度与候选重解） |
| 连通性 | 每次更新均通过（否则拒绝交换） |

初始二值来自 SIMP-MMA 的 6 次迭代 + 体积保持硬截断。每次候选交换都真实求解热传导 PDE；只接受使目标下降且保持连通的交换。支持 `state_iter_*.npy/json` 中途保存、`--resume-history` 恢复，以及 `check_hook` 手动中断钩子。

## 正确性检查

- 双向更新：删除与添加成对出现，体积严格守恒（见 `reports/beso_validation.md` 自动表格与 `beso_summary.json`）。
- 固定实体/空洞：更新时强制写回 `fixed_solid=1`、`fixed_void=0`。
- 连通性：每个交换候选经 `_is_connected` 检验，失败即拒绝。
- 热–结构：最终设计由 `UnifiedEvaluator` 以 2D CST 热弹性 FEM 重算；DEMO 材料常数，标记 UNVERIFIED。

## 限制与下一步

- 当前交换采用贪心最优配对（每轮最多 3 对），未做多起始或模拟退火，容易陷入局部最优；后续可对 Top-K 候选做更大邻域搜索。
- 最小连接宽度只由连通性 + 孤立岛启发式保证，未显式施加制造最小宽度约束。
- 正式运行由用户手动执行：`python -m naura_topopt beso --config configs/simp_mma.yaml --iterations 40 --exchanges 6`。
