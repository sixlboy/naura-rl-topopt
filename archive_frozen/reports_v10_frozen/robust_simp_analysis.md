# 鲁棒 SIMP 三投影实体优化分析（DEMO / NOT OFFICIAL）

## 配置与来源

- 模块：`src/naura_topopt/topology/robust.py`；命令 `robust-simp`。
- 配置：`configs/benchmark_quick.yaml`（21×15）+ `configs/simp_mma.yaml`（SHA256 `b2ab2009…ce9c8`）；eta=0.5，delta=0.10，beta=4.0，p=3.0。
- 正式运行：`python -m naura_topopt robust-simp --config configs/benchmark_quick.yaml --iterations 6` → `runs/robust_simp_20261120_205505/`。
- 梯度核对：`robust-simp --iterations 2 --check-gradient`（41×29）最大相对误差 4.16e-4；21×15 小规模中心差分核对曾得 6.2e-6。

## 三投影语义与实测

同一设计变量场 x，三个 Heaviside 阈值为：

| 分支 | 阈值 | 物理含义 | 最终物理体积分数 | 最终分支 J [K] |
|---|---:|---|---:|---:|
| eroded | 0.60 | 最腐蚀，材料最少 | 0.2666 | 11.891 |
| intermediate | 0.50 | 名义设计 | 0.3451 | 11.279 |
| dilated | 0.40 | 最膨胀，材料最多 | 0.4243 | 17.832 |

阈值顺序 `eroded(0.6) > intermediate(0.5) > dilated(0.4)` 与实测体积顺序 `0.2666 < 0.3451 < 0.4243` 一致；阈值语义已验证，不是"改阈值挑最优"。

`J_robust = max(J_eroded, J_intermediate, J_dilated)`；本次活跃分支为 dilated，J_robust=17.832 K。硬 max 使用活跃分支梯度（有效次梯度），另提供 smooth-softmax 近似（`--smooth`）。体积约束施加在**最坏（最大）分支**上，避免以额外材料换取表观改善。

## 实体结果

- 二值化：对 intermediate 分支做体积保持硬截断（不增加材料）。
- 统一评价：二值实体 RMSE **43.4276 K**，可行性 PASS（21×15，6 迭代，DEMO 材料参数）。
- 对照：同一配置下 SIMP 直接二值化 43.436 K；BESO 后 43.134 K；Full Solid 19.872 K（体积不可比）。本轮鲁棒 SIMP 与 SIMP+Binary 的二值 RMSE 差仅 0.008 K，**尚不能证明鲁棒方法显著优于普通 SIMP**；它以更少的 PDE 调用（28 vs 59）达到近似性能。

## 限制与下一步

- 6 次迭代属低成本冒烟，不代表收敛；正式实验需用户手动运行更高预算配置。
- 最小特征尺寸仅在二值后以连通性/孤立岛启发式检查，未做严格的制造尺度约束优化。
- 下一步：在 41×29 网格上以 `robust_iter≥20`、`delta∈{0.05,0.10,0.15}` 复跑三投影，并与 BESO 在同一体积分数下比较。
