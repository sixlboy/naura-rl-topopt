# 第五阶段交付总报告：优化有效性审计与高质量实体结构搜索（DEMO / NOT OFFICIAL）

## 0. 三个终问的明确回答

**Q1：为什么现有优化结果不如 Original？**
因为本 DEMO 的物理结构使 Original 成为全局最优可行解：(1) 评估面 11 节点全部位于不可优化的背景空洞区（k=0.2 绝热），优化器无法改变它；(2) 温度 RMSE 完全由平均温度偏差主导（bias 33K vs std 0.025K），target=320K 在设计域内结构上不可达；(3) 在设计域加材料只会把热源热量导到绝热评估面使其升温（353→363K），SIMP/MMA 以 ρ=0.45 初始化被迫填材料 → RMSE 从 33.4 恶化到 43K；(4) 90% 设计节点 dJ/dρ>0 且 ρ 已在下界，优化器陷入局部最优，不会收敛到设计域全空的 Original。详见 `reports/baseline_dominance_audit.md` 与 `reports/objective_physics_analysis.md`。**这是物理问题结构决定的，不是实现 bug。**

**Q2：修复后是否找到比 Original 更好的可行二值实体结构？**
**没有。** 在统一二值评价（21×15，真实 PDE）下，5 起点搜索的最优可行设计仍是 Original 33.40K；SIMP-Binary 局部搜索最优 37.15K、Random-50% 36.51K，均不如 Original；`improvement_vs_original=0.0K`。41×29 口径同样（Original 62.09K 主导）。诚实结论：**本 DEMO 下优化未取得相对可行 Original 的收益，Original 保留为最佳已知设计。**

**Q3：改善来自初始化、算法本身还是计算预算增加？**
多起点内部，各起点经局部搜索有真实改善（SIMP 43.63→37.15，Random 43.04→36.51，约 −6.5K），但**能否达到最优完全由初始化决定**——Original 起点初始即最优，局部搜索对其无改动。增加预算（多起点总 PDE=142 vs 单起点≈10）只扩大了起点选择面，未改变"Original 最优"结论。故：**收益主要来自选择了正确的初始化，算法与预算只带来起点内的次优改善。**

## 1. 本轮实际新增/修改文件

**新增**
- `src/naura_topopt/physics/diagnostics.py`：物理审计（目标分解、评估面归属、密度扫描、梯度符号、可达性）。
- `src/naura_topopt/topology/solid_search.py`：多起点 + 体分上限/固定两模式离散实体搜索 + 收益归因。
- `scripts/verify_solid_env.py`：SAC 实体环境 8 项验收（无训练）。
- `tests/unit/test_phase5.py`：8 项回归测试。
- 报告：`baseline_dominance_audit.md`、`objective_physics_analysis.md`、`multistart_binary_optimization.md`、`phase5_comparison.md`、本文件。
- `scripts/phase5_commands.ps1`：完整 PowerShell 命令（见下）。

**修改**
- `src/naura_topopt/rl/solid_env.py`：修复 J_reference（真实 Original 二值 33.4K 而非虚高 43K）；支持 `start=original` 与可变体分；修复连通性逻辑不再注入伪材料；新增 episode 最优可行结构保留 `get_best_feasible()`。
- `src/naura_topopt/benchmark/runner.py`：修复 Volume-Matched 命名 bug（现匹配优化二值设计体分 0.28，非 Original 副本）。
- `src/naura_topopt/cli.py` / `config.py` / `commands.py`：新增 `audit`、`multistart` 命令（--help/--config/--output/--dry-run/--seed；CLI 现 19 命令）。

## 2. 实测结果汇总（全部真实 PDE 重解，DEMO）

| 项目 | 结果 |
|---|---|
| Original 二值 RMSE / 体分 / bias / std | 33.403 K / 0.1111 / +33.403 K / 0.025 K |
| Full Solid（物理上界）| 19.872 K / 0.9873（体积超限，不参与排名）|
| Volume-Matched（修复后）| 43.286 K / 0.2794（匹配 SIMP+Binary 0.2762）|
| 鲁棒 SIMP 二值 / BESO 二值 | 43.428 K / 43.134 K |
| 多起点最优可行 | Original 33.40 K（SIMP 起点最优 37.15 K，Random 36.51 K）|
| 相对 Original 改善 | **0.0 K（无收益，Original 为最佳已知）** |
| 二值化损失是否降低 | 否（鲁棒 SIMP 与普通 SIMP 差 0.008 K）|
| 公平基准 | 48 runs；A 类（同体分）BESO 最优；B 类（同上限）Original 最优；SAC 全 UNTRAINED |
| SAC 环境验收 | 7/7 PASS（start=original / 真实参考 / 可变体分 / 防刷分 / 工况无泄漏 / 最优可行保留）|

## 3. 关键物理发现（本轮核心贡献）

1. **评估面位于不可优化的背景空洞区**，这是 Original 主导的第一性原因。官方几何若不同需重算。
2. **目标是单自由度平均温度调节**，std 无区分度；target 在设计域内不可达（全场 ρ≈0.18 可达但需改评估面）。
3. **设计域加材料单调升温**，解释了所有"更多材料反而更差"的反直觉现象。
4. **连续目标与二值目标空间排序冲突**（ρ=0.1 时 J_p1=43.17 vs J_p3=37.40），惩罚延续地形与最终评价不一致。

## 4. 验证状态

- 新增 `test_phase5.py` 8/8 PASS；SAC 环境验收 7/7 PASS。
- `audit`（physics_audit.json）、`multistart`（cap+fixed 两类）、`benchmark`（48 runs）均真实运行。
- pytest 全量见最终回归段；compileall、全命令 --help 通过。
- 上一阶段测试（test_phase4 等）保持通过，未破坏回归。

## 5. 环境状态（未变）

- Python 3.12.10；RTX 5070 Ti 16GB；torch / SB3 **未安装**——未反复下载、未伪造训练。`verify_rl_readiness.py` 无 torch 时诚实 BLOCKED。
- SAC 无 checkpoint，全部 UNTRAINED；正式训练由用户手动启动。
- COMSOL 6.0 授权 UNVERIFIED、接口 BLOCKED；未绕过许可证、未运行 COMSOL。
- 官方赛题附件缺失，全部结果 **DEMO / NOT OFFICIAL**。

## 6. 已知问题与阻塞

1. DEMO 评估面几何导致 Original 主导、优化无收益 —— 这是当前最重要的已知问题，已如实记录，未人为制造正向结果。
2. 二值化损失未降低；鲁棒 SIMP 未显著优于普通 SIMP。
3. 低成本预算（21×15、单种子、短迭代）；正式高预算实验需用户手动。
4. 机械材料参数为 DEMO，未高保真验证；最小制造宽度仅启发式。

## 7. 用户手动命令（PowerShell，完整见 `scripts/phase5_commands.ps1`）

```powershell
cd .
python -m naura_topopt doctor
python -m naura_topopt validate
python -m naura_topopt audit --config configs\benchmark_quick.yaml
python -m naura_topopt baseline --config configs\benchmark_quick.yaml
python -m naura_topopt multistart --config configs\benchmark_quick.yaml --volume-mode cap --iterations 10 --per-iter 3
python -m naura_topopt multistart --config configs\benchmark_quick.yaml --volume-mode fixed --iterations 10 --per-iter 3
python scripts\verify_solid_env.py
python -m naura_topopt benchmark --config configs\benchmark_quick.yaml
# USER ONLY（装好 torch 后手动）：
python -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 20000 --seed 0 --device cuda
python -m naura_topopt hybrid --config configs\benchmark_quick.yaml --solid --resume runs\rl_<时间戳>\checkpoints\model_final.zip
```

## 8. 输入文件哈希（可追溯）
- `configs/demo_2d.yaml` SHA256 `6ba962ee9510c373…`
- `configs/benchmark_quick.yaml` SHA256 `edbe8ec47df245b1…`
- `configs/simp_mma.yaml` SHA256 `b2ab2009400cb074…`

所有结论限定于 `Python DEMO / Python FEM VALIDATED（DEMO 材料）`，未取得 COMSOL VERIFIED 或 OFFICIAL CASE VERIFIED。
